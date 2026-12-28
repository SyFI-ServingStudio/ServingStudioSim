//! 导出 GLM-5.3-Flash 训练模型在 profile.db 里缺的 kernel spec（`kernel-profile fill --work` 的工作清单），不测。
//!
//! 和 `tests.rs::dry_run_lists_missing_profile_rows` 同样的走法（每个不同的 op 单独 build，Python 没注册的单列），区别是
//! 打开 Python 侧的 collector（`begin_collect` / `issue_collected`），`VIBESIM_COLLECT_EXPORT` 让 `issue_collected` 把缺的
//! spec 写成工作清单而不是测量。节点内的多卡 kind（all_gather、reduce_scatter、moe_alltoall 等，最多一个节点 8 卡）留在
//! 清单里；单节点集群测不了的从清单里去掉：跨节点的 `p2p_inter`，以及组大于一个节点的集合通信（梯度范数的 64 卡
//! `all_reduce`）。
//!
//! ```text
//! VIBESIM_COLLECT_EXPORT=$TMPDIR/unison-profile/work.json PYTHONPATH=<worktree> \
//!   cargo test --lib glm53_flash_train::profile_fill -- --ignored --nocapture
//! ```
//!
//! 再按 run-gpu-job 用 8 卡整节点跑 `kernel-profile fill --work <清单>`。

use std::collections::BTreeSet;
use std::path::Path;

use super::model::{build, Glm53FlashTrainDeployment};
use crate::unison::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::timing::{BackendDefaults, PerfApiBridge};
use crate::unison::compile::LayerFolding;

const EXPERT_GRIDS: [(u32, u32); 2] = [(4, 16), (8, 8)];
const SEQUENCE_LENGTHS: [u32; 2] = [131072, 262144];

/// 一个节点的 GPU 数：组更大的集合通信单节点测不了。
const GPUS_PER_NODE: u64 = 8;

/// 单节点测不了的 spec：跨节点的 p2p_inter（另一个节点上的 GPU），以及 num_gpus / ep_size 大于一个节点的。
fn needs_more_than_one_node(kernel_kind: &str, spec: &serde_json::Value) -> bool {
    if kernel_kind == "p2p_inter" {
        return true;
    }
    let group_size = spec.get("num_gpus").or_else(|| spec.get("ep_size")).and_then(serde_json::Value::as_u64).unwrap_or(1);
    group_size > GPUS_PER_NODE
}

/// 导出用模型自己的部署默认表（backend 已换成实测过的实现，见 `model.rs` 的 `backend_defaults()`）。
fn backend_defaults_for_profile_fill() -> BackendDefaults {
    super::model::backend_defaults_for_tests()
}

fn model_cfg() -> Glm53FlashModelCfg {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash.json");
    Glm53FlashModelCfg::from_json(&path).unwrap()
}

/// 和 `tests.rs` 的部署相同：64 张 B200，稠密网格 (8, 1, 8)，专家网格由参数给。
fn deployment(expert_fsdp_size: u32, expert_parallel_size: u32, sequence_length: u32) -> Glm53FlashTrainDeployment {
    Glm53FlashTrainDeployment {
        gpu_name: "NVIDIA B200".into(),
        gpus_per_node: 8,
        dense_replicate_size: 8,
        dense_fsdp_size: 1,
        context_parallel_size: 8,
        expert_fsdp_size,
        expert_parallel_size,
        sequence_length,
        micro_batch_count: 1,
        cross_entropy_chunk_tokens: None,
        cross_node_profile_gpu: crate::unison::op::DEFAULT_CROSS_NODE_PROFILE_GPU.to_string(),
    }
}

/// 去掉工作清单里单节点测不了的 spec（见 [`needs_more_than_one_node`]），返回去掉的 (kind, spec 数)；
/// spec 全被去掉的 unit 整个删掉。
fn drop_multi_node_specs(work_path: &Path) -> Vec<(String, usize)> {
    let text = std::fs::read_to_string(work_path).unwrap();
    let mut document: serde_json::Value = serde_json::from_str(&text).unwrap();
    let units = document["units"].as_array_mut().unwrap();
    let mut dropped = Vec::new();
    units.retain_mut(|unit| {
        let kernel_kind = unit["kernel_kind"].as_str().unwrap().to_string();
        let specs = unit["specs"].as_array_mut().unwrap();
        let before = specs.len();
        specs.retain(|spec| !needs_more_than_one_node(&kernel_kind, spec));
        if specs.len() < before {
            dropped.push((kernel_kind, before - specs.len()));
        }
        !specs.is_empty()
    });
    std::fs::write(work_path, serde_json::to_string_pretty(&document).unwrap() + "\n").unwrap();
    dropped
}

#[test]
#[ignore = "需要 Python perf_api 和 VIBESIM_COLLECT_EXPORT（写工作清单，不测）：见模块注释"]
fn export_missing_profile_work() {
    // 没设时不跑：否则 issue_collected 会直接测量。`--include-ignored` 跑全套时走这里。
    let Ok(work_path) = std::env::var("VIBESIM_COLLECT_EXPORT") else {
        println!("没设 VIBESIM_COLLECT_EXPORT，跳过导出（见模块注释）");
        return;
    };
    let work_path = Path::new(&work_path);
    // write_units 是追加的：从空清单开始。
    let _ = std::fs::remove_file(work_path);

    let structure_bridge = PerfApiBridge::structure_only();
    let bridge = PerfApiBridge::new().unwrap();
    bridge.enable_dry_run();
    bridge.begin_collect().unwrap();
    let backend_defaults = backend_defaults_for_profile_fill();
    let mut seen_fold_keys = BTreeSet::new();
    let mut unregistered = Vec::new();
    for (expert_fsdp_size, expert_parallel_size) in EXPERT_GRIDS {
        for sequence_length in SEQUENCE_LENGTHS {
            let model = build("glm53_train".to_string(), &model_cfg(), &deployment(expert_fsdp_size, expert_parallel_size, sequence_length),
                LayerFolding::AllIdentical, &structure_bridge)
                .unwrap_or_else(|error| panic!("({expert_fsdp_size}, {expert_parallel_size}) 序列 {sequence_length} 构建失败：{error:?}"));
            // recording 含 forward / backward / optimizer / train_step 四个程序的全部调用。
            for call in &model.recording().calls {
                let Some(op_description) = &call.op_description else { continue };
                if !seen_fold_keys.insert(op_description.fold_key()) {
                    continue;
                }
                let program = &model.recording().programs[call.program_index].name;
                if let Err(error) = op_description.build(format!("glm53_train.{}", call.name), &call.name, &backend_defaults, &bridge) {
                    unregistered.push(format!("  {program:<10} {:<44} {error}", call.name));
                }
            }
        }
    }
    let report = bridge.take_dry_run_report();
    let missing: usize = report.iter().map(|kernel| kernel.missing).sum();
    bridge.issue_collected(missing).unwrap();
    let dropped = drop_multi_node_specs(work_path);

    println!("{} 个不同的 op；Python 已注册、profile.db 缺行的 kernel {} 个：", seen_fold_keys.len(), report.len());
    for row in report.iter().filter(|kernel| kernel.missing > 0) {
        println!("{row}");
    }
    println!("清单 {}，去掉单节点测不了的 spec（kind，个数）：{dropped:?}", work_path.display());
    println!("Python 侧没有注册 profiler spec 的（{} 个）：", unregistered.len());
    for line in &unregistered {
        println!("{line}");
    }
}
