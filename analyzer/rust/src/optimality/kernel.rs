//! Kernel tier — the per-location bars. Unlike the worker/pool/cluster tiers a
//! location is a single leaf pooled across workers, so it carries only the five
//! attributable-to-a-leaf buckets (batching / kernel-gap / power-gap / hw-gap /
//! hw-optimal), no idle/imbalance; a communication leaf is flagged `is_comm`. The fold's per-`(location, worker)` cells are anchored with
//! each worker's factor and summed per location.

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result};
use serde_json::{json, Value};

use super::fold::{LocationFold, RoutedWork, WorkerFoldAccumulator};
use super::ladder::{AggregateLevel, KernelContribution, KernelLadder, KernelRungs};
use super::levels::BaseRungs;
use super::prepare::KernelLocation;
use super::{ms_to_s, FOLD_RUNGS, TOP_KERNELS};

/// Anchor the fold's per-`(location, worker)` R2..R5 cells with each worker's factor
/// and sum per location → one `[R2, R3, R4a, R4b, R5]` (GPU·ms) row per location.
pub(super) fn aggregate_kernel_rungs(
    sampled_rungs_by_location_worker: &HashMap<(u32, usize), LocationFold>,
    worker_anchor_factors: &[f64],
    num_locations: usize,
) -> Vec<[f64; FOLD_RUNGS]> {
    let mut kernel_rungs_by_location = vec![[0.0; FOLD_RUNGS]; num_locations];
    for ((location_id, worker_index), cell) in sampled_rungs_by_location_worker {
        let anchor_factor = worker_anchor_factors[*worker_index];
        let location_rungs = &mut kernel_rungs_by_location[*location_id as usize];
        for rung_index in 0..FOLD_RUNGS {
            location_rungs[rung_index] += cell.rungs_ms[rung_index] * anchor_factor;
        }
    }
    kernel_rungs_by_location
}

/// Anchor each location's routing-imbalance share (observed minus balanced R2
/// contribution, [`LocationFold::routing_imbalance_ms`]) like its rungs (GPU·ms).
pub(super) fn aggregate_kernel_routing_imbalance(
    sampled_rungs_by_location_worker: &HashMap<(u32, usize), LocationFold>,
    worker_anchor_factors: &[f64],
    num_locations: usize,
) -> Vec<f64> {
    let mut routing_imbalance_by_location = vec![0.0; num_locations];
    for ((location_id, worker_index), cell) in sampled_rungs_by_location_worker {
        routing_imbalance_by_location[*location_id as usize] +=
            cell.routing_imbalance_ms * worker_anchor_factors[*worker_index];
    }
    routing_imbalance_by_location
}

/// Kernel-level bars: per location the Real (balanced) GPU·s split into batching /
/// kernel-gap / power-gap / hw-gap / hw-optimal. Top-N by Real + an `other` roll-up.
pub(super) fn kernel_levels_json(
    kernel_locations: &[KernelLocation],
    kernel_rungs_by_location: &[[f64; FOLD_RUNGS]],
    routing_imbalance_by_location: &[f64],
) -> Vec<Value> {
    let mut location_indices: Vec<usize> = (0..kernel_locations.len())
        .filter(|&location_index| {
            let rungs = &kernel_rungs_by_location[location_index];
            rungs.iter().any(|&value| value > 0.0)
        })
        .collect();
    location_indices.sort_by(|&left, &right| {
        kernel_rungs_by_location[right][0].total_cmp(&kernel_rungs_by_location[left][0])
    });
    let mut kernel_entries = Vec::new();
    let mut other_rungs = [0.0f64; FOLD_RUNGS];
    let mut other_routing_imbalance = 0.0;
    for (rank, &location_index) in location_indices.iter().enumerate() {
        if rank < TOP_KERNELS {
            let location = &kernel_locations[location_index];
            kernel_entries.push(kernel_entry_json(
                &location.name,
                &location.kind,
                location.is_communication,
                &kernel_rungs_by_location[location_index],
                routing_imbalance_by_location[location_index],
            ));
        } else {
            for rung_index in 0..FOLD_RUNGS {
                other_rungs[rung_index] += kernel_rungs_by_location[location_index][rung_index];
            }
            other_routing_imbalance += routing_imbalance_by_location[location_index];
        }
    }
    if other_rungs.iter().any(|&value| value > 0.0) {
        kernel_entries.push(kernel_entry_json(
            "other",
            "other",
            false,
            &other_rungs,
            other_routing_imbalance,
        ));
    }
    kernel_entries
}

fn kernel_entry_json(
    name: &str,
    kind: &str,
    is_communication: bool,
    kernel_rungs: &[f64; FOLD_RUNGS],
    routing_imbalance_gpu_ms: f64,
) -> Value {
    // kernel_rungs = [R2 real, R3 per-config-best, R4a sustained, R4b achievable
    // peak, R5 hardware].
    let mut entry = json!({
        "name": name,
        "kind": kind,
        "is_comm": is_communication,
        "real": ms_to_s(kernel_rungs[0]),
        "buckets": {
            "batching": ms_to_s((kernel_rungs[0] - kernel_rungs[1]).max(0.0)),
            "kernel_gap": ms_to_s((kernel_rungs[1] - kernel_rungs[2]).max(0.0)),
            "power_gap": ms_to_s((kernel_rungs[2] - kernel_rungs[3]).max(0.0)),
            "hardware_gap": ms_to_s((kernel_rungs[3] - kernel_rungs[4]).max(0.0)),
            "hardware_optimal": ms_to_s(kernel_rungs[4].max(0.0)),
        },
    });
    if routing_imbalance_gpu_ms != 0.0 {
        // `real` is the balanced R2, so for a routed leaf it is the call under
        // its forced-balance reference; `routing_imbalance` is the location's
        // share of the scope's `imbalance_routing` above it, and
        // `observed_gpu_s` the time the leaf was priced at. Absent for a
        // location that has none.
        entry["routing_imbalance"] = json!(ms_to_s(routing_imbalance_gpu_ms));
        entry["observed_gpu_s"] = json!(ms_to_s(kernel_rungs[0] + routing_imbalance_gpu_ms));
    }
    entry
}

/// The worst-headroom kernels for the report (by batching GPU·s), a quick "where
/// to look first" list next to the full kernel array in the payload.
pub(super) fn worst_batching_json(
    kernel_locations: &[KernelLocation],
    kernel_rungs_by_location: &[[f64; FOLD_RUNGS]],
    routing_imbalance_by_location: &[f64],
) -> Vec<Value> {
    let mut location_indices: Vec<usize> = (0..kernel_locations.len()).collect();
    location_indices.sort_by(|&left, &right| {
        let right_batching =
            kernel_rungs_by_location[right][0] - kernel_rungs_by_location[right][1];
        let left_batching = kernel_rungs_by_location[left][0] - kernel_rungs_by_location[left][1];
        right_batching.total_cmp(&left_batching)
    });
    location_indices
        .iter()
        .take(8)
        .filter(|&&location_index| {
            kernel_rungs_by_location[location_index][0]
                - kernel_rungs_by_location[location_index][1]
                > 0.0
        })
        .map(|&location_index| {
            let location = &kernel_locations[location_index];
            let kernel_rungs = &kernel_rungs_by_location[location_index];
            let mut entry = json!({
                "name": location.name,
                "kind": location.kind,
                "batching_gpu_s": ms_to_s(kernel_rungs[0] - kernel_rungs[1]),
                "real_gpu_s": ms_to_s(kernel_rungs[0]),
            });
            let routing_imbalance_gpu_ms = routing_imbalance_by_location[location_index];
            if routing_imbalance_gpu_ms != 0.0 {
                entry["observed_gpu_s"] =
                    json!(ms_to_s(kernel_rungs[0] + routing_imbalance_gpu_ms));
            }
            entry
        })
        .collect()
}

/// Per-worker kernel contributions for the rung-ladder renderer. Kernel values
/// are attributable only from R2 onward; the renderer represents `R1-R2`
/// imbalance and `R0-R1` idle as two explicit aggregate chunks instead of
/// inventing a per-kernel critical-path attribution for either gap. Consumes the
/// fold-order worker rungs + anchors (both in original worker order, matching
/// `sampled_rungs_by_location_worker`'s worker index).
pub(super) fn worker_kernel_ladders(
    kernel_locations: &[KernelLocation],
    workers: &[WorkerFoldAccumulator],
    worker_rungs_in_fold_order: &[BaseRungs],
    sampled_rungs_by_location_worker: &HashMap<(u32, usize), LocationFold>,
    worker_anchor_factors: &[f64],
) -> Vec<KernelLadder> {
    let mut worker_indices: Vec<usize> = (0..workers.len()).collect();
    worker_indices.sort_by(|&left, &right| {
        (&workers[left].pool_tag, workers[left].worker_id)
            .cmp(&(&workers[right].pool_tag, workers[right].worker_id))
    });

    worker_indices
        .into_iter()
        .map(|worker_index| {
            let worker = &workers[worker_index];
            let worker_rungs = &worker_rungs_in_fold_order[worker_index];
            let anchor_factor = worker_anchor_factors[worker_index];
            let mut kernel_rows: Vec<(usize, [f64; FOLD_RUNGS], RoutedWork)> = kernel_locations
                .iter()
                .enumerate()
                .filter_map(|(location_index, _)| {
                    let cell = sampled_rungs_by_location_worker
                        .get(&(location_index as u32, worker_index))?;
                    let anchored_rungs = cell.rungs_ms.map(|value| value * anchor_factor);
                    // A leaf off the critical path at R2 can be on it at a lower rung,
                    // where another stream is the slowest.
                    anchored_rungs.iter().any(|&value| value > 0.0).then_some((
                        location_index,
                        anchored_rungs,
                        cell.routed_ms.scaled(anchor_factor),
                    ))
                })
                .collect();
            kernel_rows.sort_by(|(left_id, left_rungs, _), (right_id, right_rungs, _)| {
                right_rungs[0].total_cmp(&left_rungs[0]).then_with(|| {
                    kernel_locations[*left_id]
                        .name
                        .cmp(&kernel_locations[*right_id].name)
                })
            });
            let kernels: Vec<KernelContribution> = kernel_rows
                .into_iter()
                .map(|(location_index, kernel_rungs, routed_gpu_ms)| {
                    let location = &kernel_locations[location_index];
                    KernelContribution {
                        name: location.name.clone(),
                        kind: location.kind.clone(),
                        is_comm: location.is_communication,
                        rungs: KernelRungs::from_gpu_ms(kernel_rungs)
                            .with_routed(routed_gpu_ms.scaled(1e-3)),
                        necessary_work: None,
                    }
                })
                .collect();
            KernelLadder::worker(&worker.pool_tag, worker.worker_id, worker_rungs, kernels)
        })
        .collect()
}

/// Reduce analyzer-owned worker ladders into explicit pool and cluster ladders.
/// The typed domain adds R0..R5 directly but recomputes R6/R7 from additive work.
pub(super) fn aggregate_kernel_ladders(
    worker_ladders: &[KernelLadder],
) -> Result<Vec<KernelLadder>> {
    if worker_ladders.is_empty() {
        return Ok(Vec::new());
    }
    let all_members: Vec<&KernelLadder> = worker_ladders.iter().collect();
    let mut pools: BTreeMap<String, Vec<&KernelLadder>> = BTreeMap::new();
    for ladder in worker_ladders {
        let (pool_tag, _worker_id) = ladder
            .worker_ref()
            .context("worker ladder collection contains an aggregate scope")?;
        pools.entry(pool_tag.to_string()).or_default().push(ladder);
    }

    let mut aggregates = vec![KernelLadder::aggregate(
        AggregateLevel::Cluster,
        "cluster",
        "Cluster aggregate",
        &all_members,
    )?];
    for (pool_tag, members) in pools {
        aggregates.push(KernelLadder::aggregate(
            AggregateLevel::Pool,
            &pool_tag,
            &format!("{pool_tag} aggregate"),
            &members,
        )?);
    }
    Ok(aggregates)
}

#[cfg(test)]
mod tests {
    use super::{kernel_entry_json, kernel_levels_json, KernelLocation};

    /// A routed leaf's `real` stays the balanced reference and gains the time
    /// it was priced at; any other leaf's entry carries neither field.
    #[test]
    fn routed_kernel_entry_reports_observed_time() {
        let rungs = [3000.0, 3000.0, 2000.0, 1500.0, 1000.0];
        let routed = kernel_entry_json("moe.mega_moe", "mega_moe", false, &rungs, 500.0);
        assert_eq!(routed["real"], 3.0);
        assert_eq!(routed["routing_imbalance"], 0.5);
        assert_eq!(routed["observed_gpu_s"], 3.5);
        let plain = kernel_entry_json("attn", "attn", false, &rungs, 0.0);
        assert!(plain.get("routing_imbalance").is_none());
        assert!(plain.get("observed_gpu_s").is_none());
    }

    /// A stream that is not the slowest at R2 can be the slowest at a lower rung.
    #[test]
    fn a_kernel_off_the_critical_path_at_r2_keeps_its_lower_rungs() {
        let rungs = [
            [2000.0, 1000.0, 1000.0, 1000.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 800.0],
        ];
        let locations = ["shared", "routed"].map(|name| KernelLocation {
            name: name.to_string(),
            kind: "gemm".to_string(),
            is_communication: false,
        });
        let entries = kernel_levels_json(&locations, &rungs, &[0.0, 0.0]);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[1]["buckets"]["hardware_optimal"], 0.8);
    }
}
