//! 流水线并行部署对照手写 arch，规则见 `arch_comparison`。

use crate::arch::contract::{ArchGroupInput, IterwiseUnifiedModel};
use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::Glm53FlashKernelPath;
use crate::arch::glm53_flash_vllm_fp8_pp_kda_dsa_moe::{self as original, Glm53FlashVllmFp8PpModel, Glm53FlashVllmFp8PpParallel};
use crate::arch::Glm53FlashModelCfg;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::routing::RoutingDistribution;
use crate::timing::PerfApiBridge;
use crate::unison::config_constants::ConfigConstants;
use crate::unison::compile::LayerFolding;
use crate::unison::model::arch_comparison::{assert_same, assert_same_kernels, config_file, contexts, group, hub_file, iteration, median_eval_us, missing_profile_rows, Evaluated};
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

fn facts(model: &dyn IterwiseUnifiedModel) -> (String, u16, u16, u16, bool) {
    (format!("{:?}", model.kv_cache_layout()), model.gpus_per_replica(), model.num_attn_dp_groups(), model.num_attn_shards(), model.logs_decode_kv_lens())
}

#[test]
fn structure_matches_original() {
    let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 1);
    for config in ["glm53_flash.json", "glm53_flash_nvfp4.json"] {
        for (name, parallel) in deployments() {
            let (before, after) = build_pair(config, &parallel, &demand, &PerfApiBridge::structure_only());
            assert_same_kernels(&format!("{config} {name}"), &before.cost_tree(), after.cost_tree());
            assert_eq!(facts(&before), facts(&after));
            assert_eq!(before.activation_bytes_per_token(), after.activation_bytes_per_token());
            assert_eq!(format!("{:?}", before.pipeline_kv_shares()), format!("{:?}", after.pipeline_kv_shares()));
            assert_eq!(before.stages().len(), after.stages().len());
            for (index, (before, after)) in before.stages().iter().zip(after.stages()).enumerate() {
                assert_same_kernels(&format!("{config} {name} stage {index}"), &before.cost_tree(), after.forward.tree());
                assert_eq!(facts(&**before), facts(&**after));
            }
        }
    }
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

/// routed experts（连同第二次 gate 和 scale 转置）有和共享专家重叠、串行两条分支，每次迭代走一条。没走的那条原 arch 记 0 行（`Glm53…MoeWorklet::eval` 传 num_tokens 0），DSL 记
/// 走的话会用的行数；两边都写零，不影响计价。
fn only_untaken_branch(idle_input_differences: &[String]) -> bool {
    idle_input_differences.iter().all(|kind| ["gemm_fp32_output", "elementwise", "fp8_per_token_group_quant", "nvfp4_quant", "nvfp4_fused_moe"].contains(&kind.as_str()))
}

#[test]
#[ignore = "要 profile.db"]
fn metrics_match_original() {
    let demand = ExpertDemand::corpus(&hub_file(FP8_CORPUS), 1, 0..42).unwrap();
    for (name, parallel) in deployments() {
        let missing = missing_profile_rows(|bridge| drop(build_pair("glm53_flash.json", &parallel, &demand, bridge)));
        if !missing.is_empty() {
            println!("缺 profile 行，只比结构：{name} {missing:?}");
            continue;
        }
        let (before, after) = build_pair("glm53_flash.json", &parallel, &demand, &PerfApiBridge::new().unwrap());
        for (batch_name, group) in batches() {
            let batch = iteration(1, &[group]);
            let context = format!("flash {name} {batch_name}");
            let idle = assert_same(&context, &Evaluated::iterwise(&before, before.cost_tree(), &batch), &Evaluated::iterwise(&after, after.cost_tree().clone(), &batch));
            assert!(only_untaken_branch(&idle), "{context}: {idle:?}");
            for (index, (before, after)) in before.stages().iter().zip(after.stages()).enumerate() {
                let idle = assert_same(&format!("{context} stage {index}"), &Evaluated::iterwise(&**before, before.cost_tree(), &batch),
                    &Evaluated::iterwise(&**after, after.forward.tree().clone(), &batch));
                assert!(only_untaken_branch(&idle), "{context} stage {index}: {idle:?}");
            }
        }
    }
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
