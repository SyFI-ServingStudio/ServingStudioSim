//! The stage labels of the pipeline-parallel deployment, and its evaluation time. More rules are in [`super::pipeline_program_tests`].

use crate::contract::IterwiseUnifiedModel;
use crate::model::glm52::pipeline::Glm52VllmNvfp4PpParallel;
use crate::timing::PerfApiBridge;
use crate::unison::compile::LayerFolding;
use crate::model::test_support::{iteration, median_eval_us};
use crate::model::pipeline::Pipeline;

use super::pipeline::{self, Batches};
use super::tests::{model_cfg, timed_batches, Routing, BODY_LAYERS, GPU};

/// One GPU holds all the experts, so this is the EP1 capture of SGLang TP (as in the public preset).
const POPULARITY: &str = "glm52_nvfp4/sglang/diverse_100/capture/20260829/popularity.json";

fn build(pp_size: u16, max_model_len: u32, routing: Routing, bridge: &PerfApiBridge) -> Pipeline<Batches> {
    let model = model_cfg();
    let parallel = Glm52VllmNvfp4PpParallel { pp_size, max_model_len, gpu_name: GPU.to_string() };
    let demand = routing.demand(0..BODY_LAYERS, 1, 1);
    pipeline::build("glm".to_string(), &model, &parallel, &demand, LayerFolding::AllIdentical, bridge).unwrap()
}

/// The analyzer reads the stage's place and layers from this label.
#[test]
fn a_stage_label_names_its_place_and_layers() {
    for pp_size in [2, 5, 78] {
        let model = build(pp_size, 131_072, Routing::Uniform, &PerfApiBridge::structure_only());
        for (index, stage) in model.stages().iter().enumerate() {
            let place = format!("glm pipeline stage {index} of {pp_size} [layers {}..{}]", stage.layers.start, stage.layers.end);
            assert_eq!(IterwiseUnifiedModel::cost_log_manifest(&**stage).node_labels[0].as_ref(), Some(&place));
        }
    }
}

#[test]
#[ignore = "needs profile.db; run with --release"]
fn pipeline_eval_time() {
    let model = build(4, 131_072, Routing::Popularity(POPULARITY), &PerfApiBridge::new().unwrap());
    for (batch_name, group) in timed_batches() {
        let batch = iteration(1, &[group]);
        println!("pp4 {batch_name}: {:.2} us", median_eval_us(&model, &batch));
    }
}
