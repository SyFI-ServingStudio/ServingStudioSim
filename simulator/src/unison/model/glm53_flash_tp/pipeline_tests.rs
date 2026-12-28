//! Checks of the pipeline-parallel deployments against the golden files; see `arch_comparison` for the rules.

use serde_json::json;

use crate::contract::ArchGroupInput;
use crate::unison::model::glm53_flash_config::Glm53FlashKernelPath;
use crate::arch::glm53_flash_vllm_fp8_pp_kda_dsa_moe as original;
use crate::arch::glm53_flash_vllm_fp8_pp_kda_dsa_moe::Glm53FlashVllmFp8PpModel;
use crate::unison::model::glm53_flash_tp::pipeline::Glm53FlashVllmFp8PpParallel;
use crate::unison::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::routing::RoutingDistribution;
use crate::timing::PerfApiBridge;
use crate::unison::config_constants::ConfigConstants;
use crate::unison::compile::LayerFolding;
use crate::unison::model::arch_comparison::{comparison_bridge, config_file, contexts, group, hub_file, iteration, iterwise_answers, median_eval_us, without_weights, Evaluated};
use crate::unison::model::golden::Golden;
use crate::unison::model::pipeline::Pipeline;

use super::pipeline::{self, Batches};

const FP8_CORPUS: &str = "c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/glm53_flash_fp8/vllm/balanced_c32/capture/20260924/manifest.json";

fn parallel(pp_size: u16, layer_partition: Vec<u32>, padded: bool, kernel_path: Glm53FlashKernelPath) -> Glm53FlashVllmFp8PpParallel {
    let capture_sizes = [1, 2, 4].into_iter().chain((8..256).step_by(8)).chain((256..=2048).step_by(16)).collect();
    Glm53FlashVllmFp8PpParallel {
        pp_size,
        max_model_len: 65_536,
        gpu_name: "NVIDIA B200".to_string(),
        cudagraph_capture_sizes: if padded { capture_sizes } else { Vec::new() },
        layer_partition,
        kernel_path,
    }
}

fn deployments() -> Vec<(&'static str, Glm53FlashVllmFp8PpParallel)> {
    let vllm = Glm53FlashKernelPath::default;
    vec![
        ("pp1", parallel(1, vec![], true, vllm())),
        ("pp4", parallel(4, vec![], true, vllm())),
        ("pp8", parallel(8, vec![], true, vllm())),
        ("pp4 不补齐", parallel(4, vec![], false, vllm())),
        ("pp4 按 12/11/11/11 切", parallel(4, vec![12, 11, 11, 11], true, vllm())),
        ("pp4 没有 MLA 复制、logits 分块 128 MB", parallel(4, vec![], true, Glm53FlashKernelPath { mla_layout_copies: false, indexer_max_logits_mb: 128, ..vllm() })),
    ]
}

fn build_pair(config: &str, parallel: &Glm53FlashVllmFp8PpParallel, demand: &ExpertDemand, bridge: &PerfApiBridge) -> (Glm53FlashVllmFp8PpModel, Pipeline<Batches>) {
    let model = Glm53FlashModelCfg::from_json(&config_file(config)).unwrap();
    let configs = original::build_configs(&model, parallel, demand).unwrap();
    let before = original::build("glm".to_string(), original::resolve_configs(&configs), bridge).unwrap();
    (before, pipeline::build("glm".to_string(), &model, parallel, demand, &ConfigConstants::default(), LayerFolding::AllIdentical, bridge).unwrap())
}

#[test]
fn structure_matches_original() {
    let mut golden = Golden::open("glm53_flash_tp/pipeline_structure_matches_original");
    let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 1);
    for config in ["glm53_flash.json", "glm53_flash_nvfp4.json"] {
        for (name, parallel) in deployments() {
            let (before, after) = build_pair(config, &parallel, &demand, &PerfApiBridge::structure_only());
            let context = format!("{config} {name}");
            golden.original_kernels(&context, &before.cost_tree());
            golden.check_kernels(&context, after.cost_tree());
            golden.original_answer(&context, without_weights(iterwise_answers(&before)));
            golden.check_answer(&context, without_weights(iterwise_answers(&after)));
            let handoff = format!("{context} handoff");
            golden.original_answer(&handoff, json!([before.activation_bytes_per_token(), format!("{:?}", before.pipeline_kv_shares())]));
            golden.check_answer(&handoff, json!([after.activation_bytes_per_token(), format!("{:?}", after.pipeline_kv_shares())]));
            assert_eq!(before.stages().len(), after.stages().len());
            for (index, (before, after)) in before.stages().iter().zip(after.stages()).enumerate() {
                let context = format!("{config} {name} stage {index}");
                golden.original_kernels(&context, &before.cost_tree());
                golden.check_kernels(&context, after.forward.tree());
                golden.original_answer(&context, without_weights(iterwise_answers(&**before)));
                golden.check_answer(&context, without_weights(iterwise_answers(&**after)));
            }
        }
    }
    golden.finish();
}

fn batches() -> Vec<(&'static str, ArchGroupInput)> {
    vec![
        ("decode ×37", group(&[], &contexts(37, 900))),
        ("decode ×300", group(&[], &contexts(300, 2_000))),
        ("短上下文 decode", group(&[], &contexts(20, 40))),
        ("prefill", group(&[(0, 3_000), (0, 1_000)], &[])),
        ("prefill 8192", group(&[(0, 8_192)], &[])),
        ("混合", group(&[(20_000, 1_024), (0, 200)], &contexts(60, 4_000))),
        ("短 append", group(&[(6_000, 1), (0, 1)], &contexts(9, 4_000))),
        ("只有短 append", group(&[(6_000, 1)], &[])),
    ]
}

/// The routed experts (with the second gate and the scale transpose) have two branches, overlapping the shared expert or in series; an
/// iteration takes one. The branch not taken records 0 rows on one side and the rows it would use on the other. Both write zero, so the
/// Inputs of slots that did not run are not compared.
#[test]
#[ignore = "要 profile.db"]
fn metrics_match_original() {
    let mut golden = Golden::open("glm53_flash_tp/pipeline_metrics_match_original").ignoring_zero_row_inputs_of(&["gemm_fp32_output", "elementwise", "fp8_per_token_group_quant", "nvfp4_quant", "nvfp4_fused_moe"]);
    let demand = ExpertDemand::corpus(&hub_file(FP8_CORPUS), 1, 0..42).unwrap();
    for (name, parallel) in deployments() {
        let bridge = comparison_bridge(name, |bridge| drop(build_pair("glm53_flash.json", &parallel, &demand, bridge)));
        let (before, after) = build_pair("glm53_flash.json", &parallel, &demand, &bridge);
        for (batch_name, group) in batches() {
            let batch = iteration(1, &[group]);
            let context = format!("flash {name} {batch_name}");
            golden.original(&context, &Evaluated::iterwise(&before, before.cost_tree(), &batch));
            golden.check(&context, &Evaluated::iterwise(&after, after.cost_tree().clone(), &batch));
            for (index, (before, after)) in before.stages().iter().zip(after.stages()).enumerate() {
                let context = format!("{context} stage {index}");
                golden.original(&context, &Evaluated::iterwise(&**before, before.cost_tree(), &batch));
                golden.check(&context, &Evaluated::iterwise(&**after, after.forward.tree().clone(), &batch));
            }
        }
    }
    golden.finish();
}

#[test]
#[ignore = "要 profile.db，用 --release 跑"]
fn eval_time() {
    let demand = ExpertDemand::corpus(&hub_file(FP8_CORPUS), 1, 0..42).unwrap();
    let bridge = PerfApiBridge::new().unwrap();
    for (name, parallel) in deployments() {
        let (before, after) = build_pair("glm53_flash.json", &parallel, &demand, &bridge);
        for (batch_name, group) in [batches().swap_remove(0), batches().swap_remove(5)] {
            let batch = iteration(1, &[group]);
            println!("flash {name} {batch_name}: 原 {:.2} us，DSL {:.2} us", median_eval_us(&before, &batch), median_eval_us(&after, &batch));
        }
    }
}
