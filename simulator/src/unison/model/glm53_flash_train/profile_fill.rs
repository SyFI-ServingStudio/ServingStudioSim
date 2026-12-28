//! Exports the kernel specs of the GLM-5.3-Flash training model that profile.db lacks, as a work list for `kernel-profile fill --work`.
//! Measures nothing.
//!
//! Like `tests.rs::dry_run_lists_missing_profile_rows` it builds each distinct op separately and lists the ones Python has not registered.
//! It also turns on the Python collector (`begin_collect` / `issue_collected`): `VIBESIM_COLLECT_EXPORT` makes `issue_collected` write the
//! missing specs to a work list instead of measuring them. Multi-GPU kinds within a node (all_gather, reduce_scatter, moe_alltoall, ...; at
//! most 8 GPUs) stay in the list. Specs a single-node cluster cannot measure are dropped: `p2p_inter` across nodes, and collectives whose
//! group is larger than a node (the 64-GPU `all_reduce` of the gradient norm).
//!
//! ```text
//! VIBESIM_COLLECT_EXPORT=$TMPDIR/unison-profile/work.json PYTHONPATH=<worktree> \
//!   cargo test --lib glm53_flash_train::profile_fill -- --ignored --nocapture
//! ```
//! Then run `kernel-profile fill --work <list>` on a whole 8-GPU node, following run-gpu-job.

use std::collections::BTreeSet;
use std::path::Path;

use super::model::{build, Glm53FlashTrainDeployment};
use crate::unison::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::timing::{BackendDefaults, PerfApiBridge};
use crate::unison::compile::LayerFolding;

const EXPERT_GRIDS: [(u32, u32); 2] = [(4, 16), (8, 8)];
const SEQUENCE_LENGTHS: [u32; 2] = [131072, 262144];

/// GPUs in a node: collectives over a larger group cannot be measured on one node.
const GPUS_PER_NODE: u64 = 8;

/// Specs one node cannot measure: p2p_inter (its peer GPU is on another node), and num_gpus / ep_size larger than a node.
fn needs_more_than_one_node(kernel_kind: &str, spec: &serde_json::Value) -> bool {
    if kernel_kind == "p2p_inter" {
        return true;
    }
    let group_size = spec.get("num_gpus").or_else(|| spec.get("ep_size")).and_then(serde_json::Value::as_u64).unwrap_or(1);
    group_size > GPUS_PER_NODE
}

/// The model's own deployment defaults (measured backends, see `backend_defaults()` in `model.rs`).
fn backend_defaults_for_profile_fill() -> BackendDefaults {
    super::model::backend_defaults_for_tests()
}

fn model_cfg() -> Glm53FlashModelCfg {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/glm53_flash.json");
    Glm53FlashModelCfg::from_json(&path).unwrap()
}

/// The deployment of `tests.rs`: 64 B200, dense grid (8, 1, 8), expert grid from the arguments.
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

/// Drops the specs one node cannot measure (see [`needs_more_than_one_node`]) from the work list and returns the dropped
/// (kind, spec count); a unit with no spec left is removed.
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
#[ignore = "needs Python perf_api and VIBESIM_COLLECT_EXPORT (writes a work list, measures nothing): see the module docs"]
fn export_missing_profile_work() {
    // Do not run when unset: issue_collected would then measure. A full run with `--include-ignored` gets here.
    let Ok(work_path) = std::env::var("VIBESIM_COLLECT_EXPORT") else {
        println!("VIBESIM_COLLECT_EXPORT is not set, skipping the export (see the module docs)");
        return;
    };
    let work_path = Path::new(&work_path);
    // write_units appends: start from an empty list.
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
                .unwrap_or_else(|error| panic!("({expert_fsdp_size}, {expert_parallel_size}) sequence {sequence_length}: build failed: {error:?}"));
            // The recording holds every call of the forward / backward / optimizer / train_step programs.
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

    println!("{} distinct ops; {} kernels registered in Python with rows missing in profile.db:", seen_fold_keys.len(), report.len());
    for row in report.iter().filter(|kernel| kernel.missing > 0) {
        println!("{row}");
    }
    println!("work list {}, dropped specs that one node cannot measure (kind, count): {dropped:?}", work_path.display());
    println!("no profiler spec registered in Python ({}):", unregistered.len());
    for line in &unregistered {
        println!("{line}");
    }
}
