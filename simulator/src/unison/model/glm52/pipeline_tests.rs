//! The pipeline-parallel deployment against its golden, by the rules in [`super::tests`].

use serde_json::json;

use crate::contract::IterwiseUnifiedModel;
use crate::unison::model::glm52::pipeline::Glm52VllmNvfp4PpParallel;
use crate::timing::PerfApiBridge;
use crate::unison::compile::LayerFolding;
use crate::unison::model::arch_comparison::{comparison_bridge, iteration, iterwise_answers, median_eval_us, Evaluated};
use crate::unison::model::golden::Golden;
use crate::unison::model::pipeline::Pipeline;

use super::pipeline::{self, Batches};
use super::tests::{batches, model_cfg, Routing, BODY_LAYERS, GPU};

/// One GPU holds all the experts, so this is the EP1 capture of SGLang TP (as in the public preset).
const POPULARITY: &str = "glm52_nvfp4/sglang/diverse_100/capture/20260829/popularity.json";

fn build(pp_size: u16, max_model_len: u32, routing: Routing, bridge: &PerfApiBridge) -> Pipeline<Batches> {
    let model = model_cfg();
    let parallel = Glm52VllmNvfp4PpParallel { pp_size, max_model_len, gpu_name: GPU.to_string() };
    let demand = routing.demand(0..BODY_LAYERS, 1, 1);
    pipeline::build("glm".to_string(), &model, &parallel, &demand, LayerFolding::AllIdentical, bridge).unwrap()
}

#[test]
fn pipeline_structure_matches_golden() {
    let mut golden = Golden::open("glm52/pipeline_structure_matches_original");
    for pp_size in [2, 4, 5, 8, 26, 78] {
        let model = build(pp_size, 131_072, Routing::Uniform, &PerfApiBridge::structure_only());
        let context = format!("pp{pp_size}");
        golden.check_kernels(&context, model.cost_tree());
        golden.check_answer(&context, iterwise_answers(&model));
        let handoff = format!("{context} handoff");
        golden.check_answer(&handoff, json!([model.activation_bytes_per_token(), model.pipeline_kv_cache_layout(), format!("{:?}", model.pipeline_kv_shares())]));
        for (index, stage) in model.stages().iter().enumerate() {
            let context = format!("pp{pp_size} stage {index}");
            golden.check_kernels(&context, stage.forward.tree());
            golden.check_answer(&context, iterwise_answers(&**stage));
            let layers = format!("{context} layers");
            golden.check_answer(&layers, (stage.layers.start, stage.layers.end));
            // The analyzer reads the stage's place and layers from this label.
            let place = format!("glm pipeline stage {index} of {pp_size} [layers {}..{}]", stage.layers.start, stage.layers.end);
            assert_eq!(IterwiseUnifiedModel::cost_log_manifest(&**stage).node_labels[0].as_ref(), Some(&place));
        }
    }
    golden.finish();
}

#[test]
#[ignore = "要 profile.db"]
fn pipeline_metrics_match_golden() {
    let mut golden = Golden::open("glm52/pipeline_metrics_match_original");
    for (pp_size, max_model_len) in [(4, 8_192), (4, 131_072), (8, 131_072), (8, 1_048_576)] {
        let routing = Routing::Popularity(POPULARITY);
        let deployment = format!("pp{pp_size} max_model_len={max_model_len}");
        let bridge = comparison_bridge(&deployment, |bridge| drop(build(pp_size, max_model_len, routing, bridge)));
        let model = build(pp_size, max_model_len, routing, &bridge);
        for (batch_name, group) in batches(max_model_len) {
            let batch = iteration(1, &[group]);
            let context = format!("{deployment} {batch_name}");
            golden.check(&context, &Evaluated::iterwise(&model, model.cost_tree().clone(), &batch));
            for (index, stage) in model.stages().iter().enumerate() {
                let context = format!("{context} stage {index}");
                golden.check(&context, &Evaluated::iterwise(&**stage, stage.forward.tree().clone(), &batch));
            }
        }
    }
    golden.finish();
}

#[test]
#[ignore = "要 profile.db，用 --release 跑"]
fn pipeline_eval_time() {
    let model = build(4, 131_072, Routing::Popularity(POPULARITY), &PerfApiBridge::new().unwrap());
    for (batch_name, group) in [batches(131_072).swap_remove(1), batches(131_072).swap_remove(7)] {
        let batch = iteration(1, &[group]);
        println!("pp4 {batch_name}: {:.2} us", median_eval_us(&model, &batch));
    }
}
