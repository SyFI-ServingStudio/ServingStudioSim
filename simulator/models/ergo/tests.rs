//! What the Ergo programs refuse, and what a pipeline sends and calls its stages. The numbers are in
//! `tests/golden/arch/deployments/ergo_*`.

use super::*;
use contract::{ArchGroupInput, SpeculativeArchGroupInput, SpeculativeDecodeInput};
use crate::pipeline::ErgoPpParallel;
use crate::config::{DEFAULT_FUSED_AG_MIN_ROWS, DEFAULT_FUSED_RS_MIN_ROWS, ErgoBackends};
use model_shared::cuda_graphs::CudaGraphs;
use kernel::routing::RoutingDistribution;
use kernel::CostNode;
use model_testing::test_support::{config_file, median_eval_us, median_us};
use model_shared::pipeline::pp_indices;

const MAX_MODEL_LEN: u32 = 1 << 20;

fn load_target() -> ErgoModelCfg {
    ErgoModelCfg::from_json(&config_file("ergo_mxfp4.json")).unwrap()
}

fn load_draft() -> DsparkConfig {
    DsparkConfig::from_json(&config_file("ergo_dspark.json")).unwrap()
}

fn uniform_demand(model: &ErgoModelCfg) -> ExpertDemand {
    ExpertDemand::popularity(&RoutingDistribution::uniform(model.num_experts), model.num_moe_layers())
}

// ───────────────────────── Deployments ─────────────────────────

fn parallel(tp: u16, dp: u16, draft_tokens: u32) -> ErgoParallel {
    ErgoParallel {
        tp_size: tp,
        dp_size: dp,
        gpu_name: "NVIDIA B200".to_string(),
        max_model_len: MAX_MODEL_LEN,
        max_batch_tokens: 8192,
        graphs: CudaGraphs::default(),
        draft_tokens,
        fused_ag_min_rows: DEFAULT_FUSED_AG_MIN_ROWS,
        fused_rs_min_rows: DEFAULT_FUSED_RS_MIN_ROWS,
        residual: Default::default(),
        expert_exchange: None,
        attention: Default::default(),
        decode_kv_splits: None,
        all_reduce: Default::default(),
        logits_exchange: Default::default(),
        backends: ErgoBackends::default(),
    }
}

/// The model, or `None` after printing the row when profile_db lacks one it needs.
fn unless_rows_are_missing<Model>(name: &str, built: Result<Model, BuildError>) -> Option<Model> {
    match built {
        Ok(model) => Some(model),
        Err(BuildError::MissingEntry { kind, backend, spec }) => {
            println!("{name} cannot be built: missing {kind} / {backend} {spec:?}");
            None
        }
        Err(error) => panic!("{name}: {error:?}"),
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
    SpeculativeArchInput { draft_tokens, groups: groups.iter().map(Group::speculative).collect(), tokens_per_source_rank: vec![], drafts_unused: false, dsa_cp: Vec::new() }
}

fn iterwise_input(groups: Vec<ArchGroupInput>) -> UnifiedArchInput {
    UnifiedArchInput { redistributed_prefix_tokens: vec![], back_pass: None, tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(), groups }
}

fn root_label(root: &CostNode) -> &str {
    match root {
        CostNode::Labeled { label, .. } => label,
        _ => panic!("the tree's root has no label"),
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

fn pipeline_parallel(pp_size: u16) -> ErgoPpParallel {
    ErgoPpParallel { pp_size, gpu_name: "NVIDIA B200".into(), max_model_len: MAX_MODEL_LEN, max_batch_tokens: 8192, graphs: CudaGraphs::default(), backends: ErgoBackends::default() }
}

/// Each stage names its layers, and every stage and the whole refuse what one GPU does not run.
#[test]
fn a_pipeline_names_its_stages_and_sends_two_hidden_states() {
    let target = load_target();
    for stage_count in [1, 3, 8] {
        let pipeline = pipeline::Pipeline::build("ergo".into(), &target, pipeline_parallel(stage_count), &uniform_demand(&target), LayerFolding::AllIdentical, &PerfApiBridge::structure_only()).unwrap();
        // The residual stream goes to the next stage in fp32 beside a bf16 tensor of the same width.
        assert_eq!(pipeline.activation_bytes_per_token(), if stage_count == 1 { 0 } else { u64::from(target.hidden_size) * (4 + 2) });
        for (index, (stage, (start, end))) in pipeline.stages().iter().zip(pp_indices(target.num_hidden_layers, stage_count)).enumerate() {
            assert_eq!(root_label(&stage.cost_tree().root), format!("ergo.stage_{index} [layers {start}..{end}; TP1/EP1]"));
        }
        for model in pipeline.stages().iter().map(|stage| stage.as_ref() as &dyn IterwiseUnifiedModel).chain([&pipeline as &dyn IterwiseUnifiedModel]) {
            for (index, input) in rejected_iterwise_inputs().iter().enumerate() {
                assert!(model.check_input(input).is_err(), "pp{stage_count} input {index}");
            }
        }
    }
}

/// Inputs and deployments that must be rejected.
#[test]
fn rejects_invalid_inputs_and_deployments() {
    let bridge = PerfApiBridge::structure_only();
    let (target, draft) = (load_target(), load_draft());
    let demand = uniform_demand(&target);
    let folding = LayerFolding::AllIdentical;

    let model = build("ergo".into(), &target, None, parallel(8, 1, 0), &demand, folding, &bridge).unwrap();
    for (index, input) in rejected_iterwise_inputs().iter().enumerate() {
        assert!(IterwiseUnifiedModel::check_input(&model, input).is_err(), "input {index}");
    }
    let model = build("ergo".into(), &target, Some(&draft), parallel(8, 1, 8), &demand, folding, &bridge).unwrap();
    let wrong_depth = speculative_input(&[Group { prefills: vec![], decodes: vec![(100, 8)] }], 7);
    for (index, input) in rejected_groups().iter().map(|groups| speculative_input(groups, 8)).chain([wrong_depth]).enumerate() {
        assert!(SpeculativeUnifiedModel::check_input(&model, &input).is_err(), "speculative input {index}");
    }

    for (tp, dp) in [(0, 1), (1, 0), (3, 1), (16, 1), (1, 3)] {
        assert!(build("ergo".into(), &target, None, parallel(tp, dp, 0), &demand, folding, &bridge).is_err(), "tp{tp} dp{dp}");
    }
    assert!(build("ergo".into(), &target, None, parallel(8, 1, 8), &demand, folding, &bridge).is_err());
    let unsupported_dtype = DsparkConfig { layer_dtype: DType::Fp8E4m3, ..load_draft() };
    for (draft, draft_tokens) in [(&draft, 0), (&draft, 9), (&unsupported_dtype, 8)] {
        assert!(build("ergo".into(), &target, Some(draft), parallel(8, 1, draft_tokens), &demand, folding, &bridge).is_err(), "k={draft_tokens}");
    }
    for pp_size in [0, 65] {
        assert!(pipeline::Pipeline::build("ergo".into(), &target, pipeline_parallel(pp_size), &demand, folding, &bridge).is_err());
    }
}

/// The names of the slots a run prices.
fn slot_names(tree: &kernel::CostTree) -> Vec<&str> {
    tree.slots.iter().map(|slot| slot.name.as_str()).collect()
}

/// The launches the capture shows beside the GEMMs: Mega-MoE's input preparation, the draft's exchange of logits and its fused norms.
#[test]
fn the_draft_and_mega_moe_run_their_exchanges_and_preparation() {
    let (target, draft) = (load_target(), load_draft());
    let bridge = PerfApiBridge::structure_only();
    let model = build("ergo".into(), &target, Some(&draft), parallel(8, 1, 8), &uniform_demand(&target), LayerFolding::AllIdentical, &bridge).unwrap();
    let names = slot_names(model.forward_program().tree());
    for launch in ["moe_input_mxfp8", "draft.logits_all_to_all", "draft.first_input_norm", "draft.layers.post_norm", "draft.layers.next_input_norm"] {
        assert!(names.iter().any(|name| name.ends_with(launch)), "{launch} is not in {names:?}");
    }
}

/// Time of one evaluation: the two alternate and each takes its median. Run with release.
#[test]
#[ignore = "timing; needs profile_db and --release"]
fn evaluation_time() {
    fn print_iterwise(name: &str, model: &dyn IterwiseUnifiedModel, input: &UnifiedArchInput) {
        println!("TIME {name:16} slots {}  median {:.2} us", model.cost_log_manifest().slots.len(), median_eval_us(model, input));
    }
    let bridge = PerfApiBridge::new().unwrap();
    let (target, draft) = (load_target(), load_draft());
    let demand = uniform_demand(&target);
    let folding = LayerFolding::AllIdentical;
    let mixed = |rows: u32| Group { prefills: vec![(40_000, 1000)], decodes: decodes(32, 60_000, rows) };
    for (name, tp, dp) in [("tp8", 8, 1), ("tp4_dp2", 4, 2), ("tp1_dp8", 1, 8)] {
        if let Some(model) = unless_rows_are_missing(name, build(name.into(), &target, None, parallel(tp, dp, 0), &demand, folding, &bridge)) {
            print_iterwise(name, &model, &iterwise_input(groups_of(&[mixed(1)], dp).iter().map(Group::iterwise).collect()));
        }
        if let Some(model) = unless_rows_are_missing(name, build(name.into(), &target, Some(&draft), parallel(tp, dp, 8), &demand, folding, &bridge)) {
            let input = speculative_input(&groups_of(&[mixed(9)], dp), 8);
            println!("TIME {:16} slots {}  median {:.2} us", format!("{name}_dspark"), model.forward_program().n_slots(),
                median_us(|slots, scratch| model.eval_speculative_iter(&input, slots, scratch)));
        }
    }
    if let Some(pipeline) = unless_rows_are_missing("pp8", pipeline::Pipeline::build("pp8".into(), &target, pipeline_parallel(8), &demand, folding, &bridge)) {
        let input = iterwise_input(vec![mixed(1).iterwise()]);
        for stage in [0, 1, 7] {
            print_iterwise(&format!("pp8 stage{stage}"), pipeline.stages()[stage].as_ref(), &input);
        }
        print_iterwise("pp8 whole", &pipeline, &input);
    }
}
