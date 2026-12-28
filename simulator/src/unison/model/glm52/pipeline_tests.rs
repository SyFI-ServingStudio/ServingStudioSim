//! 流水线并行部署对照手写 arch，规则同 [`super::tests`]。

use crate::arch::contract::IterwiseUnifiedModel;
use crate::arch::glm52_vllm_nvfp4_pp_dsa_moe::{self as original, Glm52VllmNvfp4PpDsaMoeModel, Glm52VllmNvfp4PpParallel};
use crate::timing::PerfApiBridge;
use crate::unison::compile::LayerFolding;
use crate::unison::model::arch_comparison::{assert_same, assert_same_kernels, iteration, median_eval_us, comparison_bridge, Evaluated};
use crate::unison::model::pipeline::Pipeline;

use super::pipeline::{self, Batches};
use super::tests::{assert_same_facts, batches, model_cfg, Routing, BODY_LAYERS, GPU};

/// 一张卡放全部专家，用 SGLang TP 的 EP1 capture（同 public preset）。
const POPULARITY: &str = "glm52_nvfp4/sglang/diverse_100/capture/20260829/popularity.json";

fn build_pair(pp_size: u16, max_model_len: u32, routing: Routing, bridge: &PerfApiBridge) -> (Glm52VllmNvfp4PpDsaMoeModel, Pipeline<Batches>) {
    let model = model_cfg();
    let parallel = Glm52VllmNvfp4PpParallel { pp_size, max_model_len, gpu_name: GPU.to_string() };
    let demand = routing.demand(0..BODY_LAYERS, 1, 1);
    let configs = original::build_configs(&model, &parallel, &demand, false).unwrap();
    let before = original::build("glm".to_string(), original::resolve_configs(&configs), bridge).unwrap();
    (before, pipeline::build("glm".to_string(), &model, &parallel, &demand, LayerFolding::AllIdentical, bridge).unwrap())
}

#[test]
fn pipeline_structure_matches_original() {
    for pp_size in [2, 4, 5, 8, 26, 78] {
        let (before, after) = build_pair(pp_size, 131_072, Routing::Uniform, &PerfApiBridge::structure_only());
        assert_same_kernels(&format!("pp{pp_size}"), &before.cost_tree(), after.cost_tree());
        assert_same_facts(&before, &after);
        assert_eq!(before.activation_bytes_per_token(), after.activation_bytes_per_token());
        assert_eq!(format!("{:?}", before.pipeline_kv_cache_layout()), format!("{:?}", after.pipeline_kv_cache_layout()));
        assert_eq!(format!("{:?}", before.pipeline_kv_shares()), format!("{:?}", after.pipeline_kv_shares()));
        for (index, (before, after)) in before.stages().iter().zip(after.stages()).enumerate() {
            assert_eq!(before.layer_range(), (after.layers.start, after.layers.end));
            assert_same_kernels(&format!("pp{pp_size} stage {index}"), &before.cost_tree(), after.forward.tree());
            assert_same_facts(&**before, &**after);
            // The analyzer reads the stage's place and layers from this label.
            let place = format!("glm pipeline stage {index} of {pp_size} [layers {}..{}]", after.layers.start, after.layers.end);
            assert_eq!(IterwiseUnifiedModel::cost_log_manifest(&**after).node_labels[0].as_ref(), Some(&place));
        }
    }
}

#[test]
#[ignore = "要 profile.db"]
fn pipeline_metrics_match_original() {
    for (pp_size, max_model_len) in [(4, 8_192), (4, 131_072), (8, 131_072), (8, 1_048_576)] {
        let routing = Routing::Popularity(POPULARITY);
        let deployment = format!("pp{pp_size} max_model_len={max_model_len}");
        let bridge = comparison_bridge(&deployment, |bridge| drop(build_pair(pp_size, max_model_len, routing, bridge)));
        let (before, after) = build_pair(pp_size, max_model_len, routing, &bridge);
        for (batch_name, group) in batches(max_model_len) {
            let batch = iteration(1, &[group]);
            let context = format!("{deployment} {batch_name}");
            let idle = assert_same(&context, &Evaluated::iterwise(&before, before.cost_tree(), &batch), &Evaluated::iterwise(&after, after.cost_tree().clone(), &batch));
            assert!(idle.is_empty(), "{context}: {idle:?}");
            for (index, (before, after)) in before.stages().iter().zip(after.stages()).enumerate() {
                let idle = assert_same(&format!("{context} stage {index}"), &Evaluated::iterwise(&**before, before.cost_tree(), &batch),
                    &Evaluated::iterwise(&**after, after.forward.tree().clone(), &batch));
                assert!(idle.is_empty(), "{context} stage {index}: {idle:?}");
            }
        }
    }
}

#[test]
#[ignore = "要 profile.db，用 --release 跑"]
fn pipeline_eval_time() {
    let (before, after) = build_pair(4, 131_072, Routing::Popularity(POPULARITY), &PerfApiBridge::new().unwrap());
    for (batch_name, group) in [batches(131_072).swap_remove(1), batches(131_072).swap_remove(7)] {
        let batch = iteration(1, &[group]);
        println!("pp4 {batch_name}: 原 {:.2} us，DSL {:.2} us", median_eval_us(&before, &batch), median_eval_us(&after, &batch));
    }
}
