//! Compares with the goldens by the rules in [`arch_comparison`](crate::unison::model::arch_comparison), Inputs of idle slots included.

use std::path::Path;

use serde_json::json;

use super::*;
use crate::contract::{ArchGroupInput, SpeculativeArchGroupInput, SpeculativeDecodeInput};
use crate::arch::ergo_vllm_mxfp4_pp as original_pp;
use crate::unison::model::ergo::pipeline::ErgoPpParallel;
use crate::arch::ergo_vllm_mxfp4_pp::ErgoVllmMxfp4PpStageModel;
use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark as original;
use crate::unison::model::ergo::config::{DEFAULT_FUSED_AG_MIN_ROWS, DEFAULT_FUSED_RS_MIN_ROWS, ErgoBackends};
use crate::common::Fabric;
use crate::timing::routing::RoutingDistribution;
use crate::timing::CostNode;
use crate::unison::model::arch_comparison::{iterwise_answers, priced_or_structure, speculative_answers, tree_from, Evaluated};
use crate::unison::model::golden::Golden;

const MAX_MODEL_LEN: u32 = 1 << 20;

fn load_target() -> ErgoModelCfg {
    ErgoModelCfg::from_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/ergo_mxfp4.json")).unwrap()
}

fn load_draft() -> DsparkConfig {
    DsparkConfig::from_json(&Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/ergo_dspark.json")).unwrap()
}

fn uniform_demand(model: &ErgoModelCfg) -> ExpertDemand {
    ExpertDemand::popularity(&RoutingDistribution::uniform(model.num_experts), model.num_moe_layers())
}

/// The recorded routing of the public presets (`presets/public/Ergo`). MegaMoE rows in profile_db: k = 8, at most 1024 rows per rank, were
/// measured with it; k = 0 with uniform popularity. rows_per_request is k + 1.
fn corpus_demand(model: &ErgoModelCfg, rows_per_request: u32) -> ExpertDemand {
    let hub = std::env::var("HF_HUB_CACHE").expect("HF_HUB_CACHE 指向存着 UW-SyFI/servingstudio-workload 的 hub cache");
    let manifest = Path::new(&hub).join("datasets--UW-SyFI--servingstudio-workload/snapshots/e4bdbd1ecbea4b5b962b3a2b9f5a5da6e235de2b")
        .join("ergo_mxfp4/vllm_dspark_k8/diverse_100/capture/20261202/manifest.json");
    ExpertDemand::corpus(manifest.to_str().unwrap(), rows_per_request, 0..model.num_moe_layers() as usize).unwrap()
}

// ───────────────────────── Deployments ─────────────────────────

fn parallel(tp: u16, dp: u16, draft_tokens: u32) -> ErgoParallel {
    ErgoParallel {
        tp_size: tp,
        dp_size: dp,
        gpu_name: "NVIDIA B200".to_string(),
        ep_fabric: Fabric::Nvlink,
        max_model_len: MAX_MODEL_LEN,
        max_batch_tokens: 8192,
        cudagraph_capture_sizes: vec![],
        draft_tokens,
        fused_ag_min_rows: DEFAULT_FUSED_AG_MIN_ROWS,
        fused_rs_min_rows: DEFAULT_FUSED_RS_MIN_ROWS,
        backends: ErgoBackends::default(),
    }
}

/// Every TP × DP shape, plus variants of capture sizes, thresholds, and fusion always on or off.
fn deployments(draft_tokens: u32) -> Vec<(String, ErgoParallel)> {
    let base = |tp, dp| parallel(tp, dp, draft_tokens);
    vec![
        ("tp8".to_string(), base(8, 1)),
        ("tp4_dp2".to_string(), base(4, 2)),
        ("tp2_dp4".to_string(), base(2, 4)),
        ("tp1_dp8".to_string(), base(1, 8)),
        ("tp1".to_string(), base(1, 1)),
        // Capture size 508 is not a multiple of 8: 505..=508 rows pad to 508, 64 per rank; AG compares 512 rows with its threshold, RS 508.
        ("tp8_capture".to_string(), ErgoParallel { cudagraph_capture_sizes: vec![8, 64, 256, 508], fused_ag_min_rows: 512, fused_rs_min_rows: 508, ..base(8, 1) }),
        ("tp8_always_fused".to_string(), ErgoParallel { fused_ag_min_rows: 0, fused_rs_min_rows: 0, ..base(8, 1) }),
        ("tp4_dp2_never_fused".to_string(), ErgoParallel { fused_ag_min_rows: u32::MAX, fused_rs_min_rows: u32::MAX, max_batch_tokens: 2048, ..base(4, 2) }),
    ]
}

fn speculative_deployments() -> Vec<(String, ErgoParallel)> {
    let nccl_only = ErgoParallel { backends: ErgoBackends { draft_ar_fusion: vec![], ..ErgoBackends::default() }, ..parallel(8, 1, 8) };
    deployments(8).into_iter().chain([("tp8_draft_nccl".to_string(), nccl_only)]).collect()
}

/// Builds both; when both fail on rows missing from profile_db, prints what is missing, since there is nothing to compare.
fn both<Before, After>(name: &str, before: Result<Before, BuildError>, after: Result<After, BuildError>) -> Option<(Before, After)> {
    match (before, after) {
        (Ok(before), Ok(after)) => Some((before, after)),
        (Err(BuildError::MissingEntry { kind: expected, backend, spec }), Err(BuildError::MissingEntry { kind: actual, .. })) => {
            assert_eq!(expected, actual, "{name}: 两边缺的 kernel 不同");
            println!("{name} 建不出来（原 arch 同）：缺 {expected} / {backend} {spec:?}");
            None
        }
        (before, after) => panic!("{name}: 原 {:?} 新 {:?}", before.err(), after.err()),
    }
}

// ───────────────────────── Batches ─────────────────────────

/// One attention DP group: prefill chunks, and decode requests as (context, verify rows).
#[derive(Clone, Default)]
struct Group {
    prefills: Vec<(u32, u32)>,
    decodes: Vec<(u32, u32)>,
}

impl Group {
    fn speculative(&self) -> SpeculativeArchGroupInput {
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
    fn iterwise(&self) -> ArchGroupInput {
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

fn decodes(count: u32, first_context: u32, rows: u32) -> Vec<(u32, u32)> {
    (0..count).map(|index| (first_context + 1009 * index, rows)).collect()
}

/// The pattern repeated over `count` groups.
fn groups_of(pattern: &[Group], count: u16) -> Vec<Group> {
    pattern.iter().cycle().take(count.into()).cloned().collect()
}

fn speculative_input(groups: &[Group], draft_tokens: u32) -> SpeculativeArchInput {
    SpeculativeArchInput { draft_tokens, groups: groups.iter().map(Group::speculative).collect(), tokens_per_source_rank: vec![], dsa_cp: Vec::new() }
}

fn iterwise_input(groups: Vec<ArchGroupInput>) -> UnifiedArchInput {
    UnifiedArchInput { redistributed_prefix_tokens: vec![], back_pass: None, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups }
}

/// Pure decode, pure prefill, mixed, empty groups, short appends, rows on both sides of thresholds and capture sizes, skewed global decode,
/// shortened verifies.
fn batches(rows: u32) -> Vec<(String, Vec<Group>)> {
    let decode = |count: u32, first: u32| Group { prefills: vec![], decodes: decodes(count, first, rows) };
    let exact = |total: u32| Group { prefills: vec![], decodes: (0..total / rows).map(|index| (5000 + 37 * index, rows)).chain((0..total % rows).map(|index| (9000 + index, 1))).collect() };
    let skewed = |long: &[u32]| Group { prefills: vec![], decodes: long.iter().map(|&context| (context, rows)).chain(decodes(28, 1000, rows)).collect() };
    let prefill = |chunks: &[(u32, u32)]| Group { prefills: chunks.to_vec(), decodes: vec![] };
    let mut batches = vec![
        ("decode_64".to_string(), vec![decode(64, 60_000)]),
        ("decode_1_short".to_string(), vec![Group { prefills: vec![], decodes: vec![(rows, rows)] }]),
        ("decode_window_edge".to_string(), vec![Group { prefills: vec![], decodes: vec![(511, rows), (512, rows), (513, rows), (520, rows), (521, rows)] }]),
        ("decode_uneven_idle".to_string(), vec![decode(40, 900), Group::default(), decode(3, 500_000), decode(17, 31)]),
        ("decode_one_group_only".to_string(), [vec![decode(9, 12_345)], vec![Group::default(); 7]].concat()),
        ("decode_one_long".to_string(), vec![skewed(&[900_000]), decode(4, 200)]),
        ("decode_many_long".to_string(), vec![skewed(&[900_000, 300_000, 280_000, 250_000, 90_000]), skewed(&[400_000, 390_000])]),
        ("verify_truncated".to_string(), vec![Group { prefills: vec![], decodes: vec![(MAX_MODEL_LEN, 1), (1_048_570, rows.min(3)), (70_000, rows)] }, decode(5, 4000)]),
        ("short_append".to_string(), vec![Group { prefills: vec![(3000, 1), (2, 1)], decodes: decodes(6, 800, rows) }, prefill(&[(77, 1)])]),
        ("first_token_append".to_string(), vec![prefill(&[(0, 1)]), decode(2, 700)]),
        ("prefill_8192".to_string(), vec![prefill(&[(0, 8192)])]),
        ("prefill_cached".to_string(), vec![prefill(&[(100_000, 2049), (0, 1), (7, 333)]), prefill(&[(900_000, 4096)])]),
        ("mixed".to_string(), vec![Group { prefills: vec![(40_000, 1000), (512, 1), (16, 65)], decodes: decodes(20, 7000, rows) }, decode(30, 100), prefill(&[(0, 700)]), Group::default()]),
    ];
    batches.extend([1, 7, 504, 505, 508, 509, 512, 513, 1023, 1024, 2040, 2041, 2047, 2048].map(|total| (format!("rows_{total}"), vec![exact(total)])));
    batches
}

// ───────────────────────── Comparison ─────────────────────────

/// The evaluation without inputs must give the same total.
fn evaluate_iterwise(model: &dyn IterwiseUnifiedModel, input: &UnifiedArchInput) -> Evaluated {
    let evaluated = Evaluated::iterwise(model, tree_from(model.cost_log_manifest()), input);
    let plain = model.eval_iter(input, &mut Vec::new(), &mut Vec::new());
    assert_eq!(format!("{plain:?}"), format!("{:?}", evaluated.total));
    evaluated
}

fn evaluate_speculative(model: &dyn SpeculativeUnifiedModel, input: &SpeculativeArchInput) -> Evaluated {
    model.check_input(input).unwrap();
    let evaluated = Evaluated::new(tree_from(model.cost_log_manifest()), |slots, scratch, inputs| model.eval_speculative_iter_with_inputs(input, slots, scratch, inputs));
    let plain = model.eval_speculative_iter(input, &mut Vec::new(), &mut Vec::new());
    assert_eq!(format!("{plain:?}"), format!("{:?}", evaluated.total));
    evaluated
}

fn compare_without_draft(golden: &mut Golden, bridge: &PerfApiBridge, demand: &ExpertDemand) {
    let model = load_target();
    for (name, parallel) in deployments(0) {
        let (before, after) = priced_or_structure(&name, bridge, |bridge| both(&name, original::build_nospec(name.clone(), &model, parallel.clone(), demand, bridge),
            build(name.clone(), &model, None, parallel.clone(), demand, LayerFolding::AllIdentical, bridge)));
        let after: &dyn IterwiseUnifiedModel = &after;
        golden.original_answer(&name, iterwise_answers(&before));
        golden.check_answer(&name, iterwise_answers(after));
        for (batch_name, pattern) in batches(1) {
            let input = iterwise_input(groups_of(&pattern, parallel.dp_size).iter().map(Group::iterwise).collect());
            let context = format!("{name} k=0 {batch_name}");
            golden.original(&context, &evaluate_iterwise(&before, &input));
            golden.check(&context, &evaluate_iterwise(after, &input));
        }
    }
}

fn compare_with_draft(golden: &mut Golden, label: &str, deployments: Vec<(String, ErgoParallel)>, draft: &DsparkConfig, bridge: &PerfApiBridge, demand: &ExpertDemand) {
    let model = load_target();
    for (name, parallel) in deployments {
        let name = format!("{label} {name}");
        let draft_tokens = parallel.draft_tokens;
        let (before, after) = priced_or_structure(&name, bridge, |bridge| both(&name, original::build(name.clone(), &model, draft, parallel.clone(), demand, bridge),
            build(name.clone(), &model, Some(draft), parallel.clone(), demand, LayerFolding::AllIdentical, bridge)));
        let after: &dyn SpeculativeUnifiedModel = &after;
        golden.original_answer(&name, speculative_answers(&before));
        golden.check_answer(&name, speculative_answers(after));
        for (batch_name, pattern) in batches(draft_tokens + 1) {
            let input = speculative_input(&groups_of(&pattern, parallel.dp_size), draft_tokens);
            let context = format!("{name} k={draft_tokens} {batch_name}");
            golden.original(&context, &evaluate_speculative(&before, &input));
            golden.check(&context, &evaluate_speculative(after, &input));
        }
    }
}

/// Every stage and the whole pipeline. Bytes sent per token are asserted here, not in the golden: see [`pipeline`].
fn compare_pipelines(golden: &mut Golden, bridge: &PerfApiBridge, demand: &ExpertDemand) {
    let model = load_target();
    for (stage_count, cudagraph_capture_sizes) in [(8, vec![]), (1, vec![]), (3, vec![]), (5, vec![8, 64, 256, 508])] {
        let name = format!("pp{stage_count}");
        let parallel = ErgoPpParallel {
            pp_size: stage_count,
            gpu_name: "NVIDIA B200".to_string(),
            max_model_len: MAX_MODEL_LEN,
            max_batch_tokens: 8192,
            cudagraph_capture_sizes,
            backends: ErgoBackends::default(),
        };
        let (before, after) = priced_or_structure(&name, bridge, |bridge| both(&name, original_pp::build(name.clone(), &model, parallel.clone(), demand, bridge),
            pipeline::Pipeline::build(name.clone(), &model, parallel.clone(), demand, LayerFolding::AllIdentical, bridge)));
        golden.original_answer(&name, json!([before.pp_size(), before.pipeline_kv_cache_layout(), format!("{:?}", before.pipeline_kv_shares())]));
        golden.check_answer(&name, json!([after.pp_size(), after.pipeline_kv_cache_layout(), format!("{:?}", after.pipeline_kv_shares())]));
        let hidden = u64::from(model.hidden_size);
        assert_eq!(before.activation_bytes_per_token(), hidden * (2 + 2));
        assert_eq!(after.activation_bytes_per_token(), if stage_count == 1 { 0 } else { hidden * (4 + 2) });

        let mut models: Vec<(String, &dyn IterwiseUnifiedModel, &dyn IterwiseUnifiedModel)> = Vec::new();
        for (index, (before, after)) in before.stages().iter().zip(after.stages()).enumerate() {
            assert_eq!(root_label(&ErgoVllmMxfp4PpStageModel::cost_tree(before).root), root_label(&after.cost_tree().root));
            models.push((format!("{name} stage{index}"), before.as_ref(), after.as_ref()));
        }
        models.push((format!("{name} whole"), &before, &after));
        for (context, before, after) in models {
            golden.original_answer(&context, iterwise_answers(before));
            golden.check_answer(&context, iterwise_answers(after));
            for (batch_name, pattern) in batches(1) {
                let input = iterwise_input(vec![pattern[0].iterwise()]);
                let context = format!("{context} {batch_name}");
                golden.original_answer(&context, before.pipeline_send_bytes(&input));
                golden.check_answer(&context, after.pipeline_send_bytes(&input));
                golden.original(&context, &evaluate_iterwise(before, &input));
                golden.check(&context, &evaluate_iterwise(after, &input));
            }
            for rejected in rejected_iterwise_inputs() {
                assert!(before.check_input(&rejected).is_err() && after.check_input(&rejected).is_err(), "{context}");
            }
        }
    }
}

fn root_label(root: &CostNode) -> &str {
    match root {
        CostNode::Labeled { label, .. } => label,
        _ => panic!("树根没有标签"),
    }
}

/// Inputs every one-group deployment rejects: empty, append 0, context 0 or over the limit, wrong rows, wrong number of groups.
fn rejected_groups() -> Vec<Vec<Group>> {
    let prefill = |chunk: (u32, u32)| vec![Group { prefills: vec![chunk], decodes: vec![] }];
    let decode = |context: u32| vec![Group { prefills: vec![], decodes: vec![(context, 1)] }];
    vec![vec![Group::default()], prefill((5, 0)), prefill((MAX_MODEL_LEN, 1)), decode(0), decode(MAX_MODEL_LEN + 1), [decode(9), decode(9)].concat()]
}

fn rejected_iterwise_inputs() -> Vec<UnifiedArchInput> {
    let mut wrong_rows = ArchGroupInput { decode_kv_lens: vec![9], ..Group { prefills: vec![], decodes: vec![(9, 1)] }.iterwise() };
    wrong_rows.batch_tokens += 1;
    rejected_groups().iter().map(|groups| iterwise_input(groups.iter().map(Group::iterwise).collect()))
        .chain([iterwise_input(vec![wrong_rows])]).collect()
}

// ───────────────────────── Tests ─────────────────────────

#[test]
fn structure_matches_original_without_draft() {
    let mut golden = Golden::open("ergo/structure_matches_original_without_draft");
    compare_without_draft(&mut golden, &PerfApiBridge::structure_only(), &uniform_demand(&load_target()));
    golden.finish();
}

#[test]
#[ignore = "需要 profile_db 和录制的路由：HF_HUB_CACHE=<hub> PYTHONPATH=<worktree> cargo test --lib unison::model::ergo -- --ignored"]
fn metrics_match_original_without_draft() {
    let mut golden = Golden::open("ergo/metrics_match_original_without_draft");
    compare_without_draft(&mut golden, &PerfApiBridge::new().unwrap(), &uniform_demand(&load_target()));
    golden.finish();
}

#[test]
fn structure_matches_original_with_draft() {
    let mut golden = Golden::open("ergo/structure_matches_original_with_draft");
    let (bridge, demand) = (PerfApiBridge::structure_only(), uniform_demand(&load_target()));
    compare_with_draft(&mut golden, "spec k=8", speculative_deployments(), &load_draft(), &bridge, &demand);
    // A block that is not full, and MXFP8 draft layers.
    compare_with_draft(&mut golden, "k=3", deployments(3), &load_draft(), &bridge, &demand);
    let quantized = DsparkConfig { layer_dtype: DType::Mxfp8E4m3, ..load_draft() };
    compare_with_draft(&mut golden, "MXFP8 draft", deployments(8), &quantized, &bridge, &demand);
    golden.finish();
}

#[test]
#[ignore = "需要 profile_db"]
fn metrics_match_original_with_draft() {
    let mut golden = Golden::open("ergo/metrics_match_original_with_draft");
    let bridge = PerfApiBridge::new().unwrap();
    compare_with_draft(&mut golden, "corpus", speculative_deployments(), &load_draft(), &bridge, &corpus_demand(&load_target(), 9));
    compare_with_draft(&mut golden, "uniform", speculative_deployments(), &load_draft(), &bridge, &uniform_demand(&load_target()));
    golden.finish();
}

#[test]
fn pipeline_structure_matches_original() {
    let mut golden = Golden::open("ergo/pipeline_structure_matches_original");
    compare_pipelines(&mut golden, &PerfApiBridge::structure_only(), &uniform_demand(&load_target()));
    golden.finish();
}

#[test]
#[ignore = "需要 profile_db"]
fn pipeline_metrics_match_original() {
    let mut golden = Golden::open("ergo/pipeline_metrics_match_original");
    compare_pipelines(&mut golden, &PerfApiBridge::new().unwrap(), &uniform_demand(&load_target()));
    golden.finish();
}

/// Inputs and deployments that must be rejected.
#[test]
fn rejects_what_the_original_rejects() {
    let bridge = PerfApiBridge::structure_only();
    let (model, draft) = (load_target(), load_draft());
    let demand = uniform_demand(&model);
    let folding = LayerFolding::AllIdentical;

    let before = original::build_nospec("ergo".into(), &model, parallel(8, 1, 0), &demand, &bridge).unwrap();
    let after = build("ergo".into(), &model, None, parallel(8, 1, 0), &demand, folding, &bridge).unwrap();
    for (index, input) in rejected_iterwise_inputs().iter().enumerate() {
        assert!(before.check_input(input).is_err() && IterwiseUnifiedModel::check_input(&after, input).is_err(), "输入 {index}");
    }
    let before = original::build("ergo".into(), &model, &draft, parallel(8, 1, 8), &demand, &bridge).unwrap();
    let after = build("ergo".into(), &model, Some(&draft), parallel(8, 1, 8), &demand, folding, &bridge).unwrap();
    let wrong_depth = speculative_input(&[Group { prefills: vec![], decodes: vec![(100, 8)] }], 7);
    for (index, input) in rejected_groups().iter().map(|groups| speculative_input(groups, 8)).chain([wrong_depth]).enumerate() {
        assert!(before.check_input(&input).is_err() && SpeculativeUnifiedModel::check_input(&after, &input).is_err(), "投机输入 {index}");
    }

    for (tp, dp) in [(0, 1), (1, 0), (3, 1), (16, 1), (1, 3)] {
        assert!(original::build_nospec("ergo".into(), &model, parallel(tp, dp, 0), &demand, &bridge).is_err(), "原 tp{tp} dp{dp}");
        assert!(build("ergo".into(), &model, None, parallel(tp, dp, 0), &demand, folding, &bridge).is_err(), "tp{tp} dp{dp}");
    }
    assert!(original::build_nospec("ergo".into(), &model, parallel(8, 1, 8), &demand, &bridge).is_err());
    assert!(build("ergo".into(), &model, None, parallel(8, 1, 8), &demand, folding, &bridge).is_err());
    let unsupported_dtype = DsparkConfig { layer_dtype: DType::Fp8E4m3, ..load_draft() };
    for (draft, draft_tokens) in [(&draft, 0), (&draft, 9), (&unsupported_dtype, 8)] {
        assert!(original::build("ergo".into(), &model, draft, parallel(8, 1, draft_tokens), &demand, &bridge).is_err(), "原 k={draft_tokens}");
        assert!(build("ergo".into(), &model, Some(draft), parallel(8, 1, draft_tokens), &demand, folding, &bridge).is_err(), "k={draft_tokens}");
    }
    for pp_size in [0, 65] {
        let parallel = ErgoPpParallel { pp_size, gpu_name: "NVIDIA B200".into(), max_model_len: 4096, max_batch_tokens: 4096, cudagraph_capture_sizes: vec![], backends: ErgoBackends::default() };
        assert!(original_pp::build("ergo".into(), &model, parallel.clone(), &demand, &bridge).is_err());
        assert!(pipeline::Pipeline::build("ergo".into(), &model, parallel, &demand, folding, &bridge).is_err());
    }
}

/// Time of one evaluation: the two alternate and each takes its median. Run with release.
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
        println!("TIME {name:16} slots {} → {}  median {:.2} → {:.2} us", slots[0], slots[1],
            median(samples.iter().map(|sample| sample.0).collect()), median(samples.iter().map(|sample| sample.1).collect()));
    }
    fn compare_iterwise(name: &str, before: &dyn IterwiseUnifiedModel, after: &dyn IterwiseUnifiedModel, input: &UnifiedArchInput) {
        let slots = [before.cost_log_manifest().slots.len(), after.cost_log_manifest().slots.len()];
        let mut buffers = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
        let [first, second] = &mut buffers;
        compare(name, slots, || { std::hint::black_box(before.eval_iter(input, &mut first.0, &mut first.1)); }, || { std::hint::black_box(after.eval_iter(input, &mut second.0, &mut second.1)); });
    }
    let bridge = PerfApiBridge::new().unwrap();
    let (model, draft) = (load_target(), load_draft());
    let demand = uniform_demand(&model);
    let folding = LayerFolding::AllIdentical;
    let mixed = |rows: u32| Group { prefills: vec![(40_000, 1000)], decodes: decodes(32, 60_000, rows) };
    for (name, tp, dp) in [("tp8", 8, 1), ("tp4_dp2", 4, 2), ("tp1_dp8", 1, 8)] {
        let groups = groups_of(&[mixed(1)], dp);
        let built = both(name, original::build_nospec(name.into(), &model, parallel(tp, dp, 0), &demand, &bridge), build(name.into(), &model, None, parallel(tp, dp, 0), &demand, folding, &bridge));
        if let Some((before, after)) = built {
            compare_iterwise(name, &before, &after, &iterwise_input(groups.iter().map(Group::iterwise).collect()));
        }
        let built = both(name, original::build(name.into(), &model, &draft, parallel(tp, dp, 8), &demand, &bridge), build(name.into(), &model, Some(&draft), parallel(tp, dp, 8), &demand, folding, &bridge));
        if let Some((before, after)) = built {
            let input = speculative_input(&groups_of(&[mixed(9)], dp), 8);
            let mut buffers = [(Vec::new(), Vec::new()), (Vec::new(), Vec::new())];
            let [first, second] = &mut buffers;
            compare(&format!("{name}_dspark"), [before.cost_tree().n_slots(), after.forward_program().n_slots()],
                || { std::hint::black_box(before.eval_speculative_iter(&input, &mut first.0, &mut first.1)); }, || { std::hint::black_box(after.eval_speculative_iter(&input, &mut second.0, &mut second.1)); });
        }
    }
    let parallel = ErgoPpParallel { pp_size: 8, gpu_name: "NVIDIA B200".into(), max_model_len: MAX_MODEL_LEN, max_batch_tokens: 8192, cudagraph_capture_sizes: vec![], backends: ErgoBackends::default() };
    let built = both("pp8", original_pp::build("pp8".into(), &model, parallel.clone(), &demand, &bridge), pipeline::Pipeline::build("pp8".into(), &model, parallel, &demand, folding, &bridge));
    if let Some((before, after)) = built {
        let input = iterwise_input(vec![mixed(1).iterwise()]);
        for stage in [0, 1, 7] {
            compare_iterwise(&format!("pp8 stage{stage}"), before.stages()[stage].as_ref(), after.stages()[stage].as_ref(), &input);
        }
        compare_iterwise("pp8 whole", &before, &after, &input);
    }
}
