//! Evaluation time of the pipeline-parallel deployments. The numbers are in `tests/golden/arch/deployments/glm53_flash_vllm_*_pp_*`.

use crate::model::glm53_flash_config::Glm53FlashKernelPath;
use crate::model::glm53_flash_tp::pipeline::Glm53FlashVllmFp8PpParallel;
use crate::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::PerfApiBridge;
use crate::unison::config_constants::ConfigConstants;
use crate::unison::compile::LayerFolding;
use crate::model::test_support::{config_file, contexts, group, hub_file, iteration, median_eval_us};
use crate::model::pipeline::Pipeline;

use super::pipeline::{self, Batches};

const FP8_CORPUS: &str = "c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/glm53_flash_fp8/vllm/balanced_c32/capture/20260924/manifest.json";

fn build(pp_size: u16, demand: &ExpertDemand, bridge: &PerfApiBridge) -> Pipeline<Batches> {
    let model = Glm53FlashModelCfg::from_json(&config_file("glm53_flash.json")).unwrap();
    let parallel = Glm53FlashVllmFp8PpParallel {
        pp_size,
        max_model_len: 65_536,
        gpu_name: "NVIDIA B200".to_string(),
        cudagraph_capture_sizes: [1, 2, 4].into_iter().chain((8..256).step_by(8)).chain((256..=2048).step_by(16)).collect(),
        layer_partition: vec![],
        kernel_path: Glm53FlashKernelPath::default(),
    };
    pipeline::build("glm".to_string(), &model, &parallel, demand, &ConfigConstants::default(), LayerFolding::AllIdentical, bridge).unwrap()
}

#[test]
#[ignore = "needs profile.db, run with --release"]
fn eval_time() {
    let demand = ExpertDemand::corpus(&hub_file(FP8_CORPUS), 1, 0..42).unwrap();
    let bridge = PerfApiBridge::new().unwrap();
    for pp_size in [1, 4, 8] {
        let model = build(pp_size, &demand, &bridge);
        for (batch_name, group) in [("decode x37", group(&[], &contexts(37, 900))), ("mixed", group(&[(20_000, 1_024), (0, 200)], &contexts(60, 4_000)))] {
            let batch = iteration(1, &[group]);
            println!("flash pp{pp_size} {batch_name}: {:.2} us", median_eval_us(&model, &batch));
        }
    }
}
