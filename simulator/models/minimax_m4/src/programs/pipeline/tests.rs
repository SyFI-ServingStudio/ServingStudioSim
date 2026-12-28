//! What the stages send, refuse and hold, without profile.db.

use super::*;
use engine::contract::ArchGroupInput;

use crate::tests::{chunk_input, demand, evaluate_iterwise, iterwise_input, load_draft, load_target, report, Group};

#[test]
fn a_pipeline_stage_sends_three_hidden_states_and_runs_prefill_only() {
    let (model, draft) = (load_target(), load_draft());
    let pipeline = Pipeline::build("m4".into(), &model, &draft, report(1, 4, 0), &demand(&model), 2, LayerFolding::AllIdentical, &PerfApiBridge::structure_only().answering_misses()).unwrap();
    let whole = build_whole("m4".into(), &model, &draft, report(1, 4, 0), &demand(&model), 2, LayerFolding::AllIdentical, &PerfApiBridge::structure_only().answering_misses()).unwrap();
    let chunk = Group { prefills: vec![(4096, 2048)], decodes: vec![] }.iterwise();
    let full = iterwise_input(vec![chunk.clone(); 4], vec![]);
    assert_eq!(pipeline.stages()[0].pipeline_send_bytes(&full), Some(2048 * 4 * 3 * 2 * 7168));
    // A microbatch may leave ranks idle.
    let idle = iterwise_input(vec![chunk.clone(), ArchGroupInput::default(), chunk.clone(), ArchGroupInput::default()], vec![]);
    let decode = iterwise_input(vec![Group { prefills: vec![(4096, 2048)], decodes: vec![(100, 1)] }.iterwise(), chunk.clone(), chunk.clone(), chunk], vec![]);
    let over_budget = chunk_input(&[(0, 8193)], &[]).groups;
    let over_budget = iterwise_input([over_budget, vec![ArchGroupInput::default(); 3]].concat(), vec![]);
    let empty = iterwise_input(vec![ArchGroupInput::default(); 4], vec![]);
    let extra_group = iterwise_input(vec![Group { prefills: vec![(0, 9)], decodes: vec![] }.iterwise(); 5], vec![]);
    for stage in pipeline.stages().iter().map(|stage| stage.as_ref()).chain([&whole]) {
        evaluate_iterwise(stage, &full);
        evaluate_iterwise(stage, &idle);
        for refused in [&decode, &over_budget, &empty, &extra_group] {
            assert!(stage.check_input(refused).is_err());
        }
    }
}

/// Layers that do not divide evenly go to the first stages, and each stage's label says which it has.
#[test]
fn the_first_stages_take_the_layers_left_over() {
    let (model, draft) = (load_target(), load_draft());
    let built = Pipeline::build("m4".into(), &model, &draft, report(1, 4, 0), &demand(&model), 3, LayerFolding::AllIdentical, &PerfApiBridge::structure_only().answering_misses()).unwrap();
    let labels: Vec<_> = built.stages().iter().map(|stage| stage.cost_log_manifest().node_labels.iter().flatten().next().unwrap().split('[').nth(1).unwrap().to_string()).collect();
    assert_eq!(labels, ["layers 0..23: 4 dense + 19 MoE]", "layers 23..46: 0 dense + 23 MoE]", "layers 46..68: 0 dense + 22 MoE]"]);
}

