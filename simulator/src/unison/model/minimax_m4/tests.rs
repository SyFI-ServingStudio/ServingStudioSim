//! Golden tests, by the rules in [`arch_comparison`](crate::unison::model::arch_comparison); slots that did not run log the same Input.

use std::path::Path;

use serde_json::{json, Value};

use super::*;
use crate::contract::ArchGroupInput;
use crate::unison::model::minimax_m4::official::config::{OfficialStack, Plan};
use crate::arch::minimax_m4_ep_moe_dspark as original;
use crate::contract::kv_layout::PartStorage;
use crate::timing::routing::RoutingDistribution;
use crate::unison::model::minimax_m4::config::{expert_placement, nvfp4_expert_bytes, MinimaxM4Backends};
use crate::arch::minimax_m4_ep_moe_dspark::MinimaxM4TargetModel;
use crate::timing::expert_placement::SlotPlacement;
use crate::arch_selector::config::RoutingKind;
use crate::unison::model::arch_comparison::{call_configs, call_inputs, call_ran, iterwise_answers, priced_or_structure, speculative_answers, tree_from, Evaluated};
use crate::unison::model::golden::Golden;
use crate::unison::model::minimax_m4::attention::{index_key_bytes, DcpExchange};

// ───────────────────────── Deployments ─────────────────────────

pub(crate) fn load_target() -> MinimaxM4ModelCfg {
    MinimaxM4ModelCfg::from_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/minimax_m4.json")).unwrap()
}

pub(crate) fn load_draft() -> DsparkConfig {
    DsparkConfig::from_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/minimax_m4_dspark.json")).unwrap()
}

pub(crate) fn parallel(tp: u16, dp: u16) -> MinimaxM4Parallel {
    MinimaxM4Parallel {
        tp_size: tp,
        dp_size: dp,
        gpu_name: "NVIDIA B300".to_string(),
        max_model_len: 262_144,
        max_batch_tokens: 8192,
        cudagraph_capture_sizes: vec![],
        draft_tokens: 7,
        fused_ag_min_rows: u32::MAX,
        fused_rs_min_rows: u32::MAX,
        attention_prologue: AttentionPrologue::Fused,
        indexer_split: IndexerSplit::Replicated,
        attention: AttentionPlacement::HeadParallel,
        draft_nccl_all_reduce: false,
        expert_placement: SlotPlacement::Contiguous,
        backends: MinimaxM4Backends::default(),
    }
}

pub(crate) fn demand(m: &MinimaxM4ModelCfg) -> ExpertDemand {
    ExpertDemand::popularity(
        &RoutingDistribution::uniform(m.n_routed_experts),
        m.num_moe_layers(),
    )
}

/// The expert popularity used in the report (the same file as the smoke preset).
pub(super) fn report_demand(model: &MinimaxM4ModelCfg, ranks: u16) -> ExpertDemand {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/expert_popularity/minimax_m4_borrowed_dsv41flash_dspark_k5.popularity.json");
    let routing = crate::arch_selector::routing::resolve_routing_source(RoutingKind::Popularity, None, model.n_routed_experts, ranks, model.num_moe_layers(),
        model.num_experts_per_tok, path.to_str()).unwrap();
    ExpertDemand::popularity(&routing, model.num_moe_layers())
}

/// Common part of the report's smoke presets: 1M context, 8192 rows per step, fused communication always a candidate.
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

/// TP attention: the report's pf_tp8, dec_tp8, dec_ideal64, plus variants of thresholds, capture sizes and the separate prologue.
fn tensor_parallel_deployments(draft_tokens: u32) -> Vec<(String, MinimaxM4Parallel)> {
    let rows_split = MinimaxM4Parallel { indexer_split: IndexerSplit::Rows, ..separate(tensor_parallel(8, draft_tokens, 8192)) };
    // Threshold 512: padding to capture size 512 just reaches it; unpadded 505..=511 rows do too at 64 padded rows per rank.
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

/// DP attention: the report's DP8 and EP64 (64 redundant slots).
fn data_parallel_deployments(draft_tokens: u32) -> Vec<(String, MinimaxM4Parallel)> {
    vec![
        ("dp8".to_string(), report(1, 8, draft_tokens)),
        ("dp8_2048".to_string(), MinimaxM4Parallel { max_batch_tokens: 2048, ..report(1, 8, draft_tokens) }),
        ("dp64_r64".to_string(), MinimaxM4Parallel { expert_placement: expert_placement(64, false), ..report(1, 64, draft_tokens) }),
        ("dp8_forced_balance".to_string(), MinimaxM4Parallel { expert_placement: SlotPlacement::ForcedBalance { num_redundant: 0 }, ..report(1, 8, draft_tokens) }),
    ]
}

/// Requests owned by one rank: the report's G4 (two groups) and G8, with NCCL and fused draft all-reduce.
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
        // Missing rows in profile_db: neither side can be built, so there are no metrics to compare. The two sides build their kernels in
        // different orders, so the row each reports first can differ: compare every row they ask for.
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

// ───────────────────────── Config and KV layout ─────────────────────────

#[test]
fn config_reproduces_the_reports_parameter_counts() {
    let m = load_target();
    assert_eq!((m.num_dense_layers(), m.num_moe_layers()), (4, 64));
    // Report: 2.74T total, 66B active (dense intermediate 20480 as released).
    let total = m.total_params() as f64 / 1e12;
    let active = m.active_params() as f64 / 1e9;
    assert!((total - 2.74).abs() < 0.01, "total {total:.3}T");
    assert!((active - 66.0).abs() < 0.5, "active {active:.2}B");
    let d = load_draft();
    assert_eq!(
        (d.num_hidden_layers, d.block_size, d.num_aux_layers),
        (5, 7, 5)
    );
    assert_eq!(d.layer_dtype, DType::Mxfp8E4m3);
}

/// EPLB: each rank holds `(E + R) / ep` whole NVFP4 expert slots.
#[test]
fn redundant_experts_add_whole_slots_to_each_ranks_weights() {
    let m = load_target();
    let slot = u64::from(m.num_moe_layers()) * nvfp4_expert_bytes(m.expert_params());
    for ep in [8u32, 32, 64] {
        let base = m.per_gpu_weight_bytes(1, ep, 0);
        for r in [ep, 2 * ep] {
            assert_eq!(
                m.per_gpu_weight_bytes(1, ep, r) - base,
                u64::from(r / ep) * slot,
                "ep {ep} r {r}"
            );
        }
    }
    assert_eq!(
        m.per_gpu_weight_bytes(1, 32, 0) - m.per_gpu_weight_bytes(1, 64, 0),
        (384 / 32 - 384 / 64) * slot
    );
}

#[test]
fn expert_placement_follows_the_dsv41_keys() {
    assert_eq!(expert_placement(0, false), SlotPlacement::Contiguous);
    assert_eq!(
        expert_placement(32, false),
        SlotPlacement::Eplb { num_redundant: 32 }
    );
    assert_eq!(
        expert_placement(64, true),
        SlotPlacement::ForcedBalance { num_redundant: 64 }
    );
}

#[test]
fn kv_layout_replicates_the_shared_vector_and_indexer_on_tp_ranks() {
    let m = load_target();
    let d = load_draft();
    let tp8 = kv_cache_layout_placed(&m, &d, 8, false);
    tp8.check_placement(8).unwrap();
    tp8.validate().unwrap();
    assert_eq!(tp8.parts[0].name, "msa2_kv");
    assert_eq!(tp8.parts[0].per_gpu_bytes_per_entry(), 68.0 * 256.0);
    assert_eq!(tp8.parts[1].name, "msa2_index");
    assert_eq!(tp8.parts[1].per_gpu_bytes_per_entry(), 68.0 * 72.0);
    // The draft's one KV head (K and V, 256-d BF16) is replicated on every
    // TP rank and kept out of the shared pool.
    assert_eq!(
        tp8.parts[2].per_gpu_bytes_per_entry(),
        5.0 * 2.0 * 256.0 * 2.0
    );
    assert_eq!(tp8.parts[2].overhead.stored_in, PartStorage::OwnPool);
    let dp = kv_cache_layout_placed(&m, &d, 1, false);
    dp.check_placement(1).unwrap();
    assert_eq!(dp.parts[0].per_gpu_bytes_per_entry(), 68.0 * 256.0);
    // A target-only model holds no draft part.
    let target = build("m4".into(), &m, &d, MinimaxM4Parallel { draft_tokens: 0, ..parallel(1, 8) }, &demand(&m), None, LayerFolding::AllIdentical,
        &PerfApiBridge::structure_only()).unwrap();
    assert_eq!(
        SpeculativeUnifiedModel::kv_cache_layout(&target)
            .parts
            .len(),
        2
    );
}

/// The owner holds its requests' whole KV and index cache: one shard, no
/// replication, the same per-entry bytes as one DP rank.
#[test]
fn owner_kv_layout_places_each_request_on_one_rank() {
    let (m, d) = (load_target(), load_draft());
    let model = build("m4".into(), &m, &d, owner(8, 1, 7), &demand(&m), None, LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).unwrap();
    let layout = SpeculativeUnifiedModel::kv_cache_layout(&model);
    layout.check_placement(1).unwrap();
    assert_eq!(layout.parts[0].name, "msa2_kv");
    assert_eq!(layout.parts[0].per_gpu_bytes_per_entry(), 68.0 * 256.0);
    assert_eq!(layout.parts[1].per_gpu_bytes_per_entry(), 68.0 * 72.0);
    assert_eq!(
        layout.parts[2].per_gpu_bytes_per_entry(),
        5.0 * 2.0 * 256.0 * 2.0
    );
}

#[test]
fn dcp_needs_one_group_and_the_separate_prologue() {
    let (m, d) = (load_target(), load_draft());
    let dcp = |tp_size, dp_size| MinimaxM4Parallel { tp_size, dp_size, ..decode_context_parallel(DcpExchange::Fused { sync_ns: 20_340 }) };
    let fused = MinimaxM4Parallel { attention_prologue: AttentionPrologue::Fused, ..dcp(8, 1) };
    for p in [fused, dcp(4, 2), dcp(1, 1)] {
        assert!(build("x".into(), &m, &d, p, &demand(&m), None, LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).is_err());
    }
    assert!(AttentionPlacement::parse("dcp", "fused", 0.0).is_err());
    assert!(AttentionPlacement::parse("ring", "fused", 1.0).is_err());
    assert_eq!(AttentionPlacement::parse("owner", "fused", 0.0).unwrap(), AttentionPlacement::RequestOwned);
}

#[test]
fn exchange_modes_parse_and_fused_needs_its_wait() {
    assert_eq!(
        DcpExchange::parse("fused", 26.5).unwrap(),
        DcpExchange::Fused { sync_ns: 26_500 }
    );
    assert_eq!(DcpExchange::parse("nccl", 0.0).unwrap(), DcpExchange::Nccl);
    assert_eq!(DcpExchange::parse("none", 0.0).unwrap(), DcpExchange::Off);
    assert!(DcpExchange::parse("fused", 0.0).is_err());
    assert!(DcpExchange::parse("nccl", 3.0).is_err());
    assert!(DcpExchange::parse("ring", 0.0).is_err());
}

#[test]
fn index_key_is_fp4_values_plus_e4m3_scales() {
    assert_eq!(index_key_bytes(128), 72);
}

// ───────────────────────── Batches ─────────────────────────

/// One attention DP group: prefill chunks, and decode requests as (context, verify rows).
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

/// Covers decode only, prefill only, mixed, empty groups, short appends, rows on both sides of the thresholds, shortened verify. A batch
/// is a list of groups, repeated until all groups are filled.
fn batches(draft_tokens: u32, decode_only: bool) -> Vec<(&'static str, Vec<Group>)> {
    let rows = draft_tokens + 1;
    let decode = |count: u32, first: u32| Group { prefills: vec![], decodes: decodes(count, first, rows) };
    // Rows exactly on either side of a threshold: 506 / 7 / 8 … are reached with one-row requests.
    let exact = |total: u32| Group { prefills: vec![], decodes: (0..total / rows).map(|index| (5000 + 37 * index, rows)).chain((0..total % rows).map(|index| (9000 + index, 1))).collect() };
    let mut batches = vec![
        ("decode_64", vec![decode(64, 60_000)]),
        ("decode_1_short", vec![Group { prefills: vec![], decodes: vec![(rows, rows)] }]),
        ("decode_uneven_idle", vec![decode(40, 900), Group::default(), decode(3, 500_000), decode(17, 31)]),
        ("decode_one_group_only", vec![decode(9, 12_345), Group::default(), Group::default(), Group::default(), Group::default(), Group::default(), Group::default(), Group::default()]),
        // Requests close to the context limit verify only the rows that are left.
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
    // Evaluating without logging Inputs gives the same metrics.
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

// ───────────────────────── Exchanges and splits ─────────────────────────

fn build_structure(parallel: MinimaxM4Parallel) -> UnisonMinimaxM4Model {
    let model = load_target();
    build("m4".into(), &model, &load_draft(), parallel, &demand(&model), None, LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).unwrap()
}

fn chunk_input(chunks: &[(u32, u32)], redistributed_prefixes: &[u32]) -> UnifiedArchInput {
    iterwise_input(vec![Group { prefills: chunks.to_vec(), decodes: vec![] }.iterwise()], redistributed_prefixes.to_vec())
}

/// The call runs with these values, in this order, in every group of identical layers.
fn assert_every_layer_group(evaluated: &Evaluated, call: &str, field: &str, expected: &[u32]) {
    let values = call_inputs(evaluated, call, field);
    assert!(values.len() % expected.len() == 0 && values.chunks(expected.len()).all(|values| values == json!(expected).as_array().unwrap()), "{call} {field}: {values:?}, expected {expected:?}");
}

/// One 8192-row chunk after a 64K prefix at every projection width: the prefix is broadcast once at its KV + index bytes, each rank attends
/// its own 1024-row segment, and the exchanges carry the slices the width leaves off-rank.
#[test]
fn cp_prefill_splits_a_chunk_over_eight_ranks() {
    for tensor_parallel_size in [1_u16, 2, 4, 8] {
        let model = build_structure(context_parallel(tensor_parallel_size));
        assert_eq!((IterwiseUnifiedModel::gpus_per_replica(&model), IterwiseUnifiedModel::num_attn_dp_groups(&model), IterwiseUnifiedModel::num_attn_shards(&model)), (8, 1, 8));
        assert_eq!(IterwiseUnifiedModel::prefix_redistribution(&model), PrefixRedistribution::WholePrefix);
        for broadcast in [vec![65_536], vec![]] {
            let evaluated = evaluate_iterwise(&model, &chunk_input(&[(65_536, 8192)], &broadcast));
            // 68 layers x (256 B KV + 72 B index key per 4 tokens).
            assert_eq!(call_ran(&evaluated, "prefix_broadcast"), !broadcast.is_empty());
            if !broadcast.is_empty() {
                assert_eq!(call_inputs(&evaluated, "prefix_broadcast", "bytes_per_peer"), [65_536 * 68 * (256 + 18)]);
            }
            assert_every_layer_group(&evaluated, "new_kv_all_gather", "bytes_per_peer", &[1024 * 274]);
            if tensor_parallel_size == 1 {
                assert!(evaluated.tree.slots.iter().all(|slot| !slot.name.ends_with(".q_to_rows") && !slot.name.ends_with(".o_to_heads")));
            } else {
                // Each rank's rows x the heads of one rank x (256 B of q, 192 B of v).
                let heads = 128 / u32::from(tensor_parallel_size);
                assert_every_layer_group(&evaluated, "q_to_rows", "bytes_per_peer", &[1024 * heads * 256]);
                assert_every_layer_group(&evaluated, "o_to_heads", "bytes_per_peer", &[1024 * heads * 192]);
            }
            assert_every_layer_group(&evaluated, "attn_prefill", "num_rows", &[1024; 8]);
            assert_every_layer_group(&evaluated, "attn_prefill", "context_len", &[1, 2, 3, 4, 5, 6, 7, 8].map(|rank| 65_536 + rank * 1024));
            assert_every_layer_group(&evaluated, "moe.mega_moe", "num_tokens", &[1024]);
            assert_every_layer_group(&evaluated, "moe.mega_moe", "group_tokens", &[8192]);
            // One sampled row, on the group that holds the chunk's end.
            let sampled: Vec<&Value> = evaluated.tree.slots.iter().zip(&evaluated.inputs).filter(|(slot, _)| slot.name == "m4.lm_head").map(|(_, input)| &input["m"]).collect();
            let (last, others) = sampled.split_last().unwrap();
            assert!(*last == 1 && others.iter().all(|&rows| rows == 0), "{sampled:?}");
        }
    }
}

/// Uneven segments: projections see their group's rows, norms and exchanges its busiest rank, the KV gather the busiest rank of all.
#[test]
fn projections_see_the_group_and_the_kv_gather_all_ranks() {
    // By hand, with segments that end on 4-token windows and request i starting on rank i:
    // rank 0 (7,1) (8,1) | rank 1 (124,2) | rank 2 (8,4) | rank 4 (12,4) (123,1) | rank 6 (16,4) | rank 7 (20,4).
    let chunks = [(7, 17), (8, 1), (123, 3)];
    // (width, rows of each group with rows, rows of its busiest rank).
    let widths: [(u16, &[u32], &[u32]); 4] = [(1, &[2, 2, 4, 5, 4, 4], &[2, 2, 4, 5, 4, 4]), (2, &[4, 4, 5, 8], &[2, 4, 5, 4]), (4, &[8, 13], &[4, 5]), (8, &[21], &[5])];
    for (tensor_parallel_size, group_rows, busiest_rows) in widths {
        let evaluated = evaluate_iterwise(&build_structure(context_parallel(tensor_parallel_size)), &chunk_input(&chunks, &[]));
        // Rank 4 has the most rows, 5, and fills two windows, at 16 and 124.
        assert_every_layer_group(&evaluated, "new_kv_all_gather", "bytes_per_peer", &[5 * 256 + 2 * 72]);
        assert_every_layer_group(&evaluated, "attn_prefill", "num_rows", &[2, 2, 4, 5, 4, 4]);
        assert_every_layer_group(&evaluated, "in_norm", "m", busiest_rows);
        if tensor_parallel_size == 1 {
            assert_every_layer_group(&evaluated, "qkv_index_proj", "m", group_rows);
        } else {
            let heads = 128 / u32::from(tensor_parallel_size);
            let bytes = |per_head: u32| busiest_rows.iter().map(|rows| rows * heads * per_head).collect::<Vec<_>>();
            assert_every_layer_group(&evaluated, "q_proj", "m", group_rows);
            assert_every_layer_group(&evaluated, "kv_index_proj", "m", &[2, 2, 4, 5, 4, 4]);
            assert_every_layer_group(&evaluated, "q_to_rows", "bytes_per_peer", &bytes(256));
            assert_every_layer_group(&evaluated, "o_to_heads", "bytes_per_peer", &bytes(192));
        }
    }
}

#[test]
fn cp_prefill_refuses_what_it_does_not_run() {
    let model = build_structure(context_parallel(8));
    let check = |input: &UnifiedArchInput| IterwiseUnifiedModel::check_input(&model, input);
    // Uneven chunks, one shorter than the ranks.
    let short = [(7, 17), (8, 1), (123, 3)];
    evaluate_iterwise(&model, &chunk_input(&short, &[8, 123]));
    assert!(check(&chunk_input(&short, &[99])).is_err(), "no such prefix");
    assert!(check(&chunk_input(&short, &[8, 8])).is_err(), "one request each");
    assert!(check(&chunk_input(&[(0, 8)], &[0])).is_err(), "nothing resident");
    assert!(check(&chunk_input(&[(0, 8193)], &[])).is_err(), "over budget");
    assert!(check(&chunk_input(&[(0, 0)], &[])).is_err(), "no rows");
    assert!(check(&chunk_input(&[(1 << 20, 1)], &[])).is_err(), "over the context");
    let mut decode = chunk_input(&short, &[]);
    decode.groups[0].decode_kv_lens = vec![100];
    assert!(check(&decode).is_err(), "decode rows");
    let (target, draft) = (load_target(), load_draft());
    let drafting = MinimaxM4Parallel { draft_tokens: 7, ..context_parallel(8) };
    assert!(build("m4".into(), &target, &draft, drafting, &demand(&target), None, LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).is_err());
}

/// A TP group gathers what it read from the host tiers, each rank its 1/8 share; DP and the owner layout keep one copy per partition and
/// gather nothing.
#[test]
fn a_tp_prefill_gathers_its_tier_reads() {
    let model = build_structure(report(8, 1, 0));
    assert_eq!(IterwiseUnifiedModel::prefix_redistribution(&model), PrefixRedistribution::TierReads);
    assert!(!call_ran(&evaluate_iterwise(&model, &chunk_input(&[(200_000, 4096)], &[])), "tier_read_all_gather"));
    for read in [100_000_u64, 200_000] {
        let evaluated = evaluate_iterwise(&model, &chunk_input(&[(200_000, 4096)], &[read as u32]));
        assert_eq!(call_inputs(&evaluated, "tier_read_all_gather", "bytes_per_peer"), [read * 68 * 274 / 8]);
    }
    // More than the request's prefix cannot have been read.
    assert!(IterwiseUnifiedModel::check_input(&model, &chunk_input(&[(200_000, 4096)], &[200_001])).is_err());
    for parallel in [report(1, 8, 0), owner(8, 1, 0), owner(4, 2, 0)] {
        let model = build_structure(parallel);
        assert_eq!(IterwiseUnifiedModel::prefix_redistribution(&model), PrefixRedistribution::None);
        assert!(IterwiseUnifiedModel::cost_log_manifest(&model).slots.iter().all(|slot| !slot.name.contains("tier_read")));
    }
}

/// `indexer_split = rows`: the selection sees the last rank's slice (ceil(rows / 8) at full context, plus its decode requests), the keys stay
/// whole, and the block ids are all-gathered.
#[test]
fn tp8_rows_indexer_split_scores_a_slice_and_gathers_block_ids() {
    let input = speculative_input(&[Group { prefills: vec![(4096, 4096)], decodes: vec![(8192, 8); 4] }], 7);
    for (indexer_split, scored_rows) in [(IndexerSplit::Replicated, 4096), (IndexerSplit::Rows, 512)] {
        let evaluated = evaluate_speculative(&build_structure(MinimaxM4Parallel { indexer_split, ..separate(report(8, 1, 7)) }), &input);
        assert_every_layer_group(&evaluated, "indexer_prefill", "num_queries", &[scored_rows]);
        assert_every_layer_group(&evaluated, "indexer_prefill", "context_len", &[8192]);
        assert_every_layer_group(&evaluated, "index_key_compress", "num_tokens", &[4096]);
        if indexer_split == IndexerSplit::Rows {
            // Rank 7 is the busiest: 512 prefill rows + one 8-row decode request, 128 int32 block ids each.
            assert_every_layer_group(&evaluated, "indexer_select_ag", "bytes_per_peer", &[(512 + 8) * 128 * 4]);
        } else {
            assert!(evaluated.tree.slots.iter().all(|slot| !slot.name.contains("indexer_select_ag")));
        }
    }
    // One rank has nothing to gather.
    let one_rank = build_structure(MinimaxM4Parallel { indexer_split: IndexerSplit::Rows, ..separate(report(1, 8, 7)) });
    assert!(SpeculativeUnifiedModel::cost_log_manifest(&one_rank).slots.iter().all(|slot| !slot.name.contains("indexer_select_ag")));
}

/// Decode context parallelism: NCCL and none price the bytes of each exchange, fused the one-shot all-gather at the byte-equivalent BF16
/// hidden rows per rank plus a measured wait.
#[test]
fn exchange_pricing_modes_size_each_exchange() {
    let input = speculative_input(&[Group { prefills: vec![], decodes: vec![(65_536, 8); 8] }], 7);
    let evaluate = |exchange| evaluate_speculative(&build_structure(decode_context_parallel(exchange)), &input);
    // Own rows x (16 index heads x 72 + 256 + 72); all rows x 16 heads x 256; all rows x 128 x 8; all rows x 16 x (2 x 192 + 4).
    let exchanges = [("kv_index_all_gather", 8 * (16 * 72 + 256 + 72)), ("q_all_gather", 64 * 16 * 256), ("candidate_all_gather", 64 * 128 * 8), ("partial_all_to_all", 64 * 16 * (2 * 192 + 4))];
    let [nccl, off, fused] = [DcpExchange::Nccl, DcpExchange::Off, DcpExchange::Fused { sync_ns: 20_340 }].map(evaluate);
    for (call, bytes) in exchanges {
        assert_every_layer_group(&nccl, call, "bytes_per_peer", &[bytes]);
        // Off keeps the size on record and never runs the exchange.
        assert!(!call_ran(&off, call));
        let sizes: Vec<&Value> = off.tree.slots.iter().zip(&off.inputs).filter(|(slot, _)| slot.name == format!("m4.{call}")).map(|(_, input)| &input["bytes_per_peer"]).collect();
        assert!(!sizes.is_empty() && sizes.iter().all(|&size| *size == bytes), "{call}: {sizes:?}");
    }
    // Rows of 7168 BF16 columns: 11840, 262144, 65536 and 397312 B over 14336, rounded up.
    for ((call, _), rows) in exchanges.into_iter().zip([1, 19, 5, 28]) {
        assert!(call_inputs(&fused, call, "per_rank_tokens").iter().all(|ranks| *ranks == json!(vec![rows; 8])), "{call}");
    }
    // Without a profile.db only the waits take time: 20.34 us in each of the 68 layers.
    let waits = fused.total.m.time_ms - nccl.total.m.time_ms;
    assert!((waits - 68.0 * 0.020_34).abs() < 1e-4, "{waits}");
    // The merge of a row reads 8 ranks x 16 heads x 388 B and writes 16 heads x 192 B. It is priced on a copy of 1024 B in, 1024 B out.
    assert_eq!(call_configs(&nccl.tree, "combine", &["input_bytes_per_token", "output_bytes_per_token"]), json!([[1024, 1024]]));
    assert_every_layer_group(&nccl, "combine", "num_tokens", &[64 * (8 * 16 * 388 + 16 * 192) / 2048]);
}

/// 262144 tokens = 16384 blocks, 2048 per rank, and 640 tokens = 40 blocks, 5 per rank.
#[test]
fn dcp_kernels_see_one_ranks_share_of_each_context() {
    let input = speculative_input(&[Group { prefills: vec![], decodes: vec![(262_144, 8), (640, 8)] }], 7);
    let evaluated = evaluate_speculative(&build_structure(decode_context_parallel(DcpExchange::Nccl)), &input);
    // The merge sees 8 lists of min(2048, 128) candidates.
    assert_every_layer_group(&evaluated, "candidate_merge", "num_rows", &[16]);
    assert_every_layer_group(&evaluated, "candidate_merge", "row_len", &[1024]);
    // The indexer scores the local contexts, at their mean.
    assert_every_layer_group(&evaluated, "indexer_decode.official", "context_len", &[(32_768 + 80) / 2]);
}

/// A stage hands on three BF16 hidden states per row (the report's eq. 6) of all four DP ranks.
#[test]
fn a_pipeline_stage_sends_three_hidden_states_and_rejects_decode() {
    let (model, draft) = (load_target(), load_draft());
    let pipeline = pipeline::Pipeline::build("m4".into(), &model, &draft, report(1, 4, 0), &demand(&model), 2, LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).unwrap();
    let chunk = Group { prefills: vec![(4096, 2048)], decodes: vec![] }.iterwise();
    let full = iterwise_input(vec![chunk.clone(); 4], vec![]);
    assert_eq!(pipeline.stages()[0].pipeline_send_bytes(&full), Some(2048 * 4 * 3 * 2 * 7168));
    // A microbatch may leave ranks idle.
    let idle = iterwise_input(vec![chunk.clone(), ArchGroupInput::default(), chunk.clone(), ArchGroupInput::default()], vec![]);
    let decode = iterwise_input(vec![Group { prefills: vec![(4096, 2048)], decodes: vec![(100, 1)] }.iterwise(), chunk.clone(), chunk.clone(), chunk], vec![]);
    for stage in pipeline.stages().iter().map(|stage| stage.as_ref()).chain([&pipeline.whole]) {
        evaluate_iterwise(stage, &full);
        evaluate_iterwise(stage, &idle);
        assert!(stage.check_input(&decode).is_err());
    }
}

/// Every rank can fill its own budget in one step, so the group's collectives are measured up to all of them together.
#[test]
fn collectives_cover_a_step_with_every_budget_full() {
    let (budget, chunk) = (8192_u64, (0, 8192));
    // (deployment, chunks of one step, rows its projection group can hold).
    let deployments = [(owner(8, 1, 0), vec![chunk; 8], 8 * budget), (owner(4, 2, 0), vec![chunk; 8], 4 * budget), (report(8, 1, 0), vec![chunk], budget), (context_parallel(8), vec![chunk], budget),
        (context_parallel(4), vec![chunk], budget / 2)];
    for (parallel, chunks, group_rows) in deployments {
        let context = format!("{:?} tp{}", parallel.attention, parallel.tp_size);
        let is_owner = parallel.attention == AttentionPlacement::RequestOwned;
        let groups = chunks.iter().map(|&chunk| Group { prefills: vec![chunk], decodes: vec![] }.iterwise()).collect();
        let evaluated = evaluate_iterwise(&build_structure(parallel), &iterwise_input(groups, vec![]));
        let mut full = 0;
        for (slot, input) in evaluated.tree.slots.iter().zip(&evaluated.inputs) {
            let (Some(limit), Some(ranks)) = (slot.kernel_config["max_total_tokens"].as_u64(), input["per_rank_tokens"].as_array()) else { continue };
            let rows: u64 = ranks.iter().map(|rows| rows.as_u64().unwrap()).sum();
            assert!(rows <= limit, "{context} {}: {rows} rows over {limit}", slot.name);
            if is_owner {
                assert_eq!(limit, group_rows, "{context} {}", slot.name);
            }
            full += u32::from(rows == group_rows);
        }
        assert!(full > 0, "{context}: no collective saw the full group");
    }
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

// ───────────────────────── Tests ─────────────────────────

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

/// Context-parallel prefill: number of chunks, broadcast prefixes, fewer rows than ranks (some ranks and projection groups are empty).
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

/// Prefixes read from the host tiers: every target-only deployment declares the golden's redistribution, gathers the same bytes in the
/// same pieces, and rejects the same reads.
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

/// Pipelines: each stage and the whole pipeline. The report's deployments are pp1dp8, pp2dp4, pp4dp2, pp8dp1 and pp1dp1; in pp3 the
/// layers do not divide evenly.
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

/// The two official graphs: the report's deployment (TP7 with up to 64 requests, 5125 pages), plus a request limit off a segment
/// boundary, a page pool smaller than the request count, and a one-request graph.
fn compare_official(golden: &mut Golden, stack: OfficialStack, bridge: &PerfApiBridge) {
    let config = |file: &str| Path::new(env!("CARGO_MANIFEST_DIR")).join(file);
    let is_dcp = stack == OfficialStack::Dcp8;
    // (max requests, pages, use the report's expert popularity file, context limit)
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
                // Both miss rows; the kernels are built in different orders, so the first missing row can differ.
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
        // Contexts from short to long, with every accepted row count in 1..=8.
        let requests = |count: u32| (0..count).map(|index| (1 + 2999 * index, 8, 1 + index % 8)).collect::<Vec<_>>();
        let mut inputs = vec![
            ("one".to_string(), step(&[], &[(40_000, 8, 5)])),
            ("shortest_history".to_string(), step(&[], &[(1, 8, 8)])),
            ("draft_window_edge".to_string(), step(&[], &[(2040, 8, 2)])),
            ("append_after_prefix".to_string(), step(&[900], &[])),
            ("longest_truncated".to_string(), step(&[], &[(max_context, 1, 1)])),
        ];
        // Request counts exactly on either side of the capture segments.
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

/// The draft graphs of the official engine: what each launches on one rank, and the work of each launch.
#[test]
fn official_draft_graphs_launch_what_the_vendor_compiles() {
    let config = |file: &str| Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config").join(file);
    let build = |stack: OfficialStack, max_requests: u32, pool_pages: Option<u64>| {
        let router_bias = (stack == OfficialStack::Tp7Batch).then_some(0.0);
        let plan = Plan { stack, max_context: 1 << 20, max_requests, pool_pages, router_bias, request_block_popularity_file: None };
        official::build("m4", "B300-SXM-288GB", &config("minimax_m4.json"), &config("minimax_m4_dspark.json"), plan, 7, &PerfApiBridge::structure_only()).unwrap()
    };
    // What one step launches on every rank, in order: path, role, requests, work per request.
    let launches = |model: &official::UnisonOfficialModel, input: &SpeculativeArchInput| {
        let evaluated = evaluate_speculative(model, input);
        let on_rank = |rank: u32| -> Vec<Value> {
            evaluated.tree.slots.iter().zip(&evaluated.inputs).filter(|(slot, input)| slot.kind == "official_dspark" && slot.kernel_config["rank"] == rank && input["batch_size"] != 0)
                .map(|(slot, input)| json!([slot.kernel_config["path"], slot.kernel_config["role"], input["batch_size"], input["work_per_request"]])).collect()
        };
        let first = on_rank(0);
        assert!((1..8).all(|rank| on_rank(rank) == first));
        first
    };
    // Commit works on the rows it retires, attention on the draft's context, the FFN and the Markov head on neither.
    let paged = |path: &str, commit: f64, context: f64| {
        let mut expected = vec![json!([path, "commit", 1, commit])];
        for layer in 0..5 {
            expected.push(json!([path, if layer == 0 { "attention_first" } else { "attention" }, 1, context]));
            expected.push(json!([path, "ffn", 1, 0.0]));
        }
        expected.push(json!([path, "markov_head", 1, 0.0]));
        expected
    };
    let decode = |history: u32, committed: u32| SpeculativeDecodeInput { kv_len: history + 8, query_len: 8, committed_rows: committed };
    let step = |appends: &[u32], decodes: Vec<SpeculativeDecodeInput>| {
        let mut group = Group { prefills: appends.iter().map(|&prefix| (prefix, 1)).collect(), decodes: decodes.iter().map(|decode| (decode.kv_len, 8)).collect() }.speculative();
        group.decode_requests = decodes;
        SpeculativeArchInput { draft_tokens: 7, groups: vec![group], tokens_per_source_rank: vec![], dsa_cp: Vec::new() }
    };
    // The window is 2048 tokens, 7 of them the draft's own rows, so a context counts at most 2041.
    // TP7 drafts before it verifies: it retires the rows of the previous step, none for a first step, and sees the old context.
    let batched = build(OfficialStack::Tp7Batch, 64, Some(5125));
    let (commit, context) = ((0.0 + 3.0) / 2.0, (4.0 + 2041.0) / 2.0);
    let mut expected = vec![json!(["tp7_batch", "commit", 2, commit]), json!(["tp7_batch", "layer_first", 2, context])];
    expected.extend(vec![json!(["tp7_batch", "layer", 2, context]); 4]);
    expected.push(json!(["tp7_batch", "markov_head", 2, 0.0]));
    assert_eq!(launches(&batched, &step(&[4], vec![decode(10_000, 3)])), expected);
    // A single request takes the paged graph of the same engine.
    assert_eq!(launches(&batched, &step(&[], vec![decode(10_000, 3)])), paged("tp7_paged", 3.0, 2041.0));
    // DCP8 drafts after it verifies: it retires this step's rows and sees the context with them.
    let decode_context_parallel = build(OfficialStack::Dcp8, 1, None);
    assert_eq!(launches(&decode_context_parallel, &step(&[], vec![decode(4, 7)])), paged("dcp8", 7.0, 11.0));
    assert_eq!(launches(&decode_context_parallel, &step(&[], vec![decode(10_000, 6)])), paged("dcp8", 6.0, 2041.0));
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

/// The two foldings differ only in the shape of the cost tree.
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

/// Inputs and deployments that must be rejected.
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
    let demand = demand(&model);
    for (index, parallel) in deployments.into_iter().enumerate() {
        let before = original::build("m4".into(), &model, &draft, parallel.clone(), &demand, &bridge);
        let after = build("m4".into(), &model, &draft, parallel, &demand, None, LayerFolding::AllIdentical, &bridge);
        assert!(before.is_err() && after.is_err(), "部署 {index}: 原 {} 新 {}", before.is_err(), after.is_err());
    }
}

/// Time of one evaluation: both sides run alternately, median of each. Run in release:
/// `cargo test --release --lib unison::model::minimax_m4::tests::evaluation_time -- --ignored --nocapture`.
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
