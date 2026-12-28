//! What the SGLang TP deployment refuses, and its evaluation time. More rules are in [`crate::programs::sglang_tensor_parallel::program_tests`].

use crate::config::Glm52MtpMode;
use crate::programs::sglang_tensor_parallel::rules::Glm52SglangNvfp4TpDsaMoeParallel;
use engine::timing::PerfApiBridge;
use engine::unison::compile::LayerFolding;
use model_testing::test_support::{assert_refuses_bad_steps, print_eval_time};
use engine::model::iterwise::UnisonIterwiseModel;

use crate::programs::sglang_tensor_parallel;
use crate::tests::{model_cfg, timed_batches, Routing, BODY_LAYERS, GPU};

const POPULARITY: &str = "glm52_nvfp4/sglang/diverse_100/capture/20260829/popularity.json";

pub(crate) fn build(tp_size: u16, max_model_len: u32, routing: Routing, bridge: &PerfApiBridge) -> UnisonIterwiseModel {
    let parallel = Glm52SglangNvfp4TpDsaMoeParallel { tp_size, max_model_len, gpu_name: GPU.to_string() };
    let demand = routing.demand(0..BODY_LAYERS, 1, 1);
    sglang_tensor_parallel::build("glm".to_string(), &model_cfg(), &parallel, &demand, Glm52MtpMode::Off, LayerFolding::AllIdentical, bridge).unwrap()
}

#[test]
fn sglang_refuses_bad_steps() {
    assert_refuses_bad_steps(&build(4, 131_072, Routing::Uniform, &PerfApiBridge::structure_only()), 131_072);
}

#[test]
#[ignore = "needs profile.db; run with --release"]
fn sglang_eval_time() {
    let model = build(4, 131_072, Routing::Popularity(POPULARITY), &PerfApiBridge::new().unwrap());
    print_eval_time(&model, &timed_batches().map(|(name, group)| (name, vec![group])));
}
