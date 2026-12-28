//! Evaluation time of the all-to-all deployment (H200). Its rules are in [`super::all_to_all_program_tests`].

use crate::arch_selector::routing::resolve_routing_source;
use crate::arch_selector::config::RoutingKind;
use crate::model::glm52::config::{Glm52ModelCfg, Glm52MtpMode};
use crate::model::glm52::all_to_all_rules::Glm52VllmDsaMoeParallel;
use crate::timing::PerfApiBridge;
use crate::unison::compile::LayerFolding;
use crate::model::test_support::{config_file, hub_file, print_eval_time};

use super::all_to_all;
use super::tests::{timed_batches, BODY_LAYERS};

const POPULARITY: &str = "c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/glm52_fp8/vllm/ctx8k_out1k/capture/20260803/popularity.json";

#[test]
#[ignore = "needs profile.db; run with --release"]
fn all_to_all_eval_time() {
    let model = Glm52ModelCfg::from_json(&config_file("glm52_fp8.json")).unwrap();
    let routing = resolve_routing_source(RoutingKind::Popularity, None, 256, 8, BODY_LAYERS as u32, 8, Some(&hub_file(POPULARITY))).unwrap();
    let parallel = Glm52VllmDsaMoeParallel { ep_size: 8, nvl_num_gpu: 8, gpu_name: "NVIDIA H200".to_string() };
    let program = all_to_all::build("glm".to_string(), &model, &parallel, &routing, true, Glm52MtpMode::Off, LayerFolding::AllIdentical, &PerfApiBridge::new().unwrap()).unwrap();
    print_eval_time(&program, &timed_batches().map(|(name, group)| (name, vec![group])));
}
