//! Preparation stage — turn the per-worker CostTree manifests + grid peaks +
//! achievable peaks + GPU spec (with its sustained rates) into the precomputed structures the fold
//! consumes. Interns every manifest leaf into a global location and, per `(pool_tag, worker_id, section)`, precomputes
//! the mean-fold weight `α` per slot, the slot→location map, and each slot's rate
//! ceilings. No folding happens here — this is all input precompute.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use anyhow::{Context, Result};

use serde_json::Value;

use crate::trace::manifest::{Manifest, ManifestDoc};

use super::achievable::AchievablePeaks;
use super::compute_dtype::ComputeDtypeFields;
use super::grid_peaks::GridPeakCatalog;
use super::spec::GpuSpec;

/// One cost-tree location (leaf identity) pooled across workers, keyed by the
/// manifest `name` — exactly like `kernel-throughput`, so `Max` siblings and DP
/// replicas of a location pool together.
#[derive(Clone, Debug)]
pub(super) struct KernelLocation {
    pub(super) name: String,
    pub(super) kind: String,
    pub(super) is_communication: bool,
}

/// Exact manifest location set for each worker. Run-level locations are interned
/// globally for the fold, but semantic maps are architecture-local: validating one
/// worker against the global union would incorrectly fail on heterogeneous pools.
pub(super) fn kernel_locations_by_worker(
    manifests_by_worker: &BTreeMap<(String, u16), ManifestDoc>,
) -> BTreeMap<(String, u16), Vec<KernelLocation>> {
    manifests_by_worker
        .iter()
        .map(|(worker_key, manifest_doc)| {
            let mut location_index_by_name = HashMap::new();
            let mut locations = Vec::new();
            for manifest_section in &manifest_doc.sections {
                for leaf in &manifest_section.manifest.slots {
                    if location_index_by_name.contains_key(&leaf.name) {
                        continue;
                    }
                    location_index_by_name.insert(leaf.name.clone(), locations.len());
                    locations.push(KernelLocation {
                        name: leaf.name.clone(),
                        kind: leaf.kind.clone(),
                        is_communication: is_communication_kind(&leaf.kind),
                    });
                }
            }
            (worker_key.clone(), locations)
        })
        .collect()
}

/// Per `(pool_tag, worker_id, section)` structural metadata, precomputed once so
/// the hot row loop is array indexing plus one balanced fold of the section's
/// tree: the tree itself, the slot→location map, and each slot's rate ceilings.
pub(super) struct SectionFoldPlan {
    /// The section's cost tree, re-evaluated per row for every rung.
    pub(super) manifest: Manifest,
    pub(super) location_id_by_slot: Vec<u32>,
    pub(super) is_communication_by_slot: Vec<bool>,
    /// Grid-peak ceilings for R3 (`0` = no sidecar entry → that leaf's R3 = R2).
    pub(super) grid_peak_tflops_by_slot: Vec<f64>,
    pub(super) grid_peak_gbps_by_slot: Vec<f64>,
    /// R3 chooses exactly one grid throughput basis. A config is compute-capable
    /// when any fitted point reaches the GPU-spec ridge intensity; otherwise it
    /// uses bandwidth. This deliberately models the large-batch regime rather
    /// than rooflining the current small-batch point.
    pub(super) r3_uses_compute_throughput_by_slot: Vec<bool>,
    /// Back-to-back GEMM TFLOP/s of the slot's dtype class and large-copy GB/s
    /// for R4a, from `gpu/spec.json`'s `sustained` block. Each falls back to the
    /// R4b rate when not measured and is capped at it, so R4a ≥ R4b.
    pub(super) sustained_peak_tflops_by_slot: Vec<f64>,
    pub(super) sustained_peak_gbps_by_slot: Vec<f64>,
    /// Best measured GEMM TFLOP/s of the slot's dtype class and best large-copy
    /// GB/s for R4b (`0` = not measured or a comm leaf → that leaf's R4b = R4a).
    /// Each is capped at the spec peak so R5 below it stays the spec roofline.
    pub(super) achievable_peak_tflops_by_slot: Vec<f64>,
    pub(super) achievable_peak_gbps_by_slot: Vec<f64>,
    /// Hardware spec compute peak for R5 by the slot's dtype (`0` = no spec).
    pub(super) hardware_peak_tflops_by_slot: Vec<f64>,
    /// Hardware spec bandwidth for R5: HBM for a local leaf, the one-way
    /// interconnect for a communication leaf (`0` = no spec).
    pub(super) hardware_peak_gbps_by_slot: Vec<f64>,
    /// Network bytes per FLOP and per HBM byte of a local leaf whose kind
    /// fuses communication into compute (from its grid peaks; `0` for every
    /// other leaf, and one of the two is `0`). Its network bytes are its FLOPs
    /// and HBM bytes times these, and no rung puts it below those bytes at the
    /// one-way interconnect (`link_gbps`).
    pub(super) network_bytes_per_flop_by_slot: Vec<f64>,
    pub(super) network_bytes_per_byte_by_slot: Vec<f64>,
    /// One-way interconnect GB/s (`0` = no spec): the link a fused leaf's
    /// network bytes are bounded by at every rung.
    pub(super) link_gbps: f64,
    /// Slots whose kind runs routed MoE experts (`KernelDoc.routed_experts`):
    /// their local R5 is necessary work as is. All `false` until
    /// [`mark_routed_experts`] sets them from the kind vocabulary.
    pub(super) routed_experts_by_slot: Vec<bool>,
}

/// The kernel kinds whose DOC declares `routed_experts`, from the checkout's
/// kind vocabulary. An error leaves R6/R7 unavailable: without it a routed
/// expert call's work would silently read as zero.
pub(super) fn routed_expert_kinds(repo_root: Option<&Path>) -> Result<BTreeSet<String>> {
    let repo_root = repo_root.context("repo root unavailable for the kernel kind vocabulary")?;
    let vocabulary = crate::kernel_kinds::kernel_kinds(repo_root)?;
    let kinds = vocabulary["kinds"]
        .as_object()
        .context("kernel kind vocabulary has no kinds")?;
    Ok(kinds
        .iter()
        .filter(|(_, doc)| doc["routed_experts"] == Value::Bool(true))
        .map(|(kind, _)| kind.clone())
        .collect())
}

/// Flag every slot whose kind runs routed MoE experts.
pub(super) fn mark_routed_experts<'a>(
    plans: impl IntoIterator<Item = &'a mut SectionFoldPlan>,
    routed_expert_kinds: &BTreeSet<String>,
) {
    for plan in plans {
        plan.routed_experts_by_slot = plan
            .manifest
            .slots
            .iter()
            .map(|leaf| routed_expert_kinds.contains(&leaf.kind))
            .collect();
    }
}

/// Intern every manifest leaf into a global location, and precompute each
/// `(pool_tag, worker_id, section)`'s per-slot rate ceilings.
pub(super) fn build_section_fold_plans(
    manifests_by_worker: &BTreeMap<(String, u16), ManifestDoc>,
    grid_peak_catalog: &GridPeakCatalog,
    achievable_peaks: &AchievablePeaks,
    gpu_spec: &GpuSpec,
    compute_dtypes: &ComputeDtypeFields,
) -> (
    Vec<KernelLocation>,
    HashMap<(String, u16, String), SectionFoldPlan>,
) {
    let mut location_id_by_name: HashMap<String, u32> = HashMap::new();
    let mut kernel_locations: Vec<KernelLocation> = Vec::new();
    let mut section_fold_plans = HashMap::new();

    for ((pool_tag, worker_id), manifest_doc) in manifests_by_worker {
        for manifest_section in &manifest_doc.sections {
            let manifest = &manifest_section.manifest;
            let num_slots = manifest.slots.len();

            let mut location_id_by_slot = Vec::with_capacity(num_slots);
            let mut is_communication_by_slot = Vec::with_capacity(num_slots);
            let mut grid_peak_tflops_by_slot = Vec::with_capacity(num_slots);
            let mut grid_peak_gbps_by_slot = Vec::with_capacity(num_slots);
            let mut r3_uses_compute_throughput_by_slot = Vec::with_capacity(num_slots);
            let mut sustained_peak_tflops_by_slot = Vec::with_capacity(num_slots);
            let mut sustained_peak_gbps_by_slot = Vec::with_capacity(num_slots);
            let mut achievable_peak_tflops_by_slot = Vec::with_capacity(num_slots);
            let mut achievable_peak_gbps_by_slot = Vec::with_capacity(num_slots);
            let mut hardware_peak_tflops_by_slot = Vec::with_capacity(num_slots);
            let mut hardware_peak_gbps_by_slot = Vec::with_capacity(num_slots);
            let mut network_bytes_per_flop_by_slot = Vec::with_capacity(num_slots);
            let mut network_bytes_per_byte_by_slot = Vec::with_capacity(num_slots);
            for leaf in &manifest.slots {
                let is_communication = is_communication_kind(&leaf.kind);
                let is_cross_node =
                    is_cross_node_communication(&leaf.kind, &leaf.kernel_config);
                let location_id =
                    *location_id_by_name
                        .entry(leaf.name.clone())
                        .or_insert_with(|| {
                            let location_id = kernel_locations.len() as u32;
                            kernel_locations.push(KernelLocation {
                                name: leaf.name.clone(),
                                kind: leaf.kind.clone(),
                                is_communication,
                            });
                            location_id
                        });
                location_id_by_slot.push(location_id);
                is_communication_by_slot.push(is_communication);
                let peak = grid_peak_catalog
                    .get(&leaf.kind, &leaf.kernel_config)
                    .unwrap_or_default();
                grid_peak_tflops_by_slot.push(peak.tflops);
                grid_peak_gbps_by_slot.push(peak.gbps);
                let (per_flop, per_byte) = if is_communication {
                    (0.0, 0.0)
                } else {
                    (peak.network_bytes_per_flop, peak.network_bytes_per_byte)
                };
                network_bytes_per_flop_by_slot.push(per_flop);
                network_bytes_per_byte_by_slot.push(per_byte);
                let dtype = compute_dtypes.dtype(&leaf.kind, &leaf.kernel_config);
                let hardware_peak_tflops = if is_communication {
                    0.0
                } else {
                    gpu_spec.peak_tflops(dtype)
                };
                hardware_peak_tflops_by_slot.push(hardware_peak_tflops);
                // A communication leaf's resource is the link: its bytes (moved
                // per GPU) at the one-way interconnect for R5, and at the best bus
                // bandwidth among this run's configs of its kind for R4b. No
                // sustained link rate is measured, so R4a uses that burst rate.
                // gpu/spec.json has no inter-node bandwidth, so a cross-node
                // leaf's R5 is that measured R4b rate.
                let hardware_bandwidth_gbps = if is_cross_node {
                    grid_peak_catalog.best_gbps_of_kind(&leaf.kind)
                } else if is_communication {
                    gpu_spec.interconnect_one_way_gbps
                } else {
                    gpu_spec.mem_bandwidth_gbps
                };
                hardware_peak_gbps_by_slot.push(hardware_bandwidth_gbps);
                let (achievable_tflops, achievable_gbps) = if is_communication {
                    (
                        0.0,
                        cap_at_spec(
                            grid_peak_catalog.best_gbps_of_kind(&leaf.kind),
                            hardware_bandwidth_gbps,
                        ),
                    )
                } else {
                    (
                        cap_at_spec(achievable_peaks.peak_tflops(dtype), hardware_peak_tflops),
                        cap_at_spec(achievable_peaks.copy_gbps(), hardware_bandwidth_gbps),
                    )
                };
                achievable_peak_tflops_by_slot.push(achievable_tflops);
                achievable_peak_gbps_by_slot.push(achievable_gbps);
                let (sustained_tflops, sustained_gbps) = if is_communication {
                    (0.0, achievable_gbps)
                } else {
                    (
                        sustained_rate(
                            gpu_spec.sustained_tflops(dtype),
                            achievable_tflops,
                            hardware_peak_tflops,
                        ),
                        sustained_rate(
                            gpu_spec.sustained_copy_gbps,
                            achievable_gbps,
                            hardware_bandwidth_gbps,
                        ),
                    )
                };
                sustained_peak_tflops_by_slot.push(sustained_tflops);
                sustained_peak_gbps_by_slot.push(sustained_gbps);
                let hardware_ridge_flops_per_byte =
                    if hardware_peak_tflops > 0.0 && gpu_spec.mem_bandwidth_gbps > 0.0 {
                        hardware_peak_tflops * 1_000.0 / gpu_spec.mem_bandwidth_gbps
                    } else {
                        f64::INFINITY
                    };
                r3_uses_compute_throughput_by_slot.push(r3_uses_compute_throughput(
                    peak.max_arithmetic_intensity_flops_per_byte,
                    peak.tflops,
                    is_communication,
                    hardware_ridge_flops_per_byte,
                ));
            }
            section_fold_plans.insert(
                (
                    pool_tag.clone(),
                    *worker_id,
                    manifest_section.section.clone(),
                ),
                SectionFoldPlan {
                    routed_experts_by_slot: vec![false; num_slots],
                    manifest: manifest.clone(),
                    location_id_by_slot,
                    is_communication_by_slot,
                    grid_peak_tflops_by_slot,
                    grid_peak_gbps_by_slot,
                    r3_uses_compute_throughput_by_slot,
                    sustained_peak_tflops_by_slot,
                    sustained_peak_gbps_by_slot,
                    achievable_peak_tflops_by_slot,
                    achievable_peak_gbps_by_slot,
                    hardware_peak_tflops_by_slot,
                    hardware_peak_gbps_by_slot,
                    network_bytes_per_flop_by_slot,
                    network_bytes_per_byte_by_slot,
                    link_gbps: gpu_spec.interconnect_one_way_gbps,
                },
            );
        }
    }
    (kernel_locations, section_fold_plans)
}

/// R4a's rate: the sustained measurement, capped at R4b's peak rate (or the spec
/// when no peak was measured) so R4a ≥ R4b; without a sustained measurement it
/// is R4b's rate, so the power gap reads zero rather than absorbing the kernel gap.
fn sustained_rate(sustained: f64, peak: f64, spec: f64) -> f64 {
    if sustained <= 0.0 {
        return peak;
    }
    cap_at_spec(sustained, if peak > 0.0 { peak } else { spec })
}

/// A measured rate above the spec peak (a cache-resident effect, or a stale
/// spec entry) would push R4b below R5; cap it so R4b ≥ R5 always holds. With no
/// spec peak (`0`), the measured rate stands alone.
fn cap_at_spec(measured: f64, spec: f64) -> f64 {
    if spec > 0.0 {
        measured.min(spec)
    } else {
        measured
    }
}

fn r3_uses_compute_throughput(
    max_arithmetic_intensity_flops_per_byte: f64,
    peak_tflops: f64,
    is_communication: bool,
    hardware_ridge_flops_per_byte: f64,
) -> bool {
    !is_communication
        && peak_tflops > 0.0
        && max_arithmetic_intensity_flops_per_byte >= hardware_ridge_flops_per_byte
}

/// Collective / point-to-point leaves: their resource is the network, so every
/// rung limits their bytes by a link rate, and R6 counts them as unnecessary.
///
/// `sparse_mla_shard_q` is here: it is one Triton kernel that only stores
/// query / output rows into the peers' symmetric-memory buffers between two
/// barriers (the ShardQ token/head exchange), with no arithmetic of its own.
///
/// A kind that fuses communication into compute (`fused_ag_gemm`,
/// `cute_gemm_rs`, `mega_moe*`, its DOC's `fuses_communication`) is not: it is
/// a local leaf whose network bytes only bound it from below (see
/// `SectionFoldPlan::network_bytes_per_flop_by_slot`).
///
/// `moe_alltoall` is here because it is the MoE expert-parallel exchange itself:
/// leaving it out of this list would limit hundreds of milliseconds of MNNVL
/// traffic by HBM, as optimizable local compute.
///
/// `moe_alltoall_prepare` deliberately stays on the compute side. Its time is
/// dominated by the local atomics/index kernels that build the send layout
/// (`computeCountAndIndice` and friends); it only wraps a tiny metadata exchange,
/// so classifying it as communication would erase real local work.
pub(super) fn is_communication_kind(kind: &str) -> bool {
    matches!(
        kind,
        "all_reduce"
            | "all_reduce_fusion"
            | "all_reduce_residual_rms_norm"
            | "all_gather"
            | "reduce_scatter"
            | "all_to_all"
            | "fixed_collective"
            | "moe_alltoall"
            | "moe_ep_all_gather"
            | "moe_ep_quantized_all_gather"
            | "row_all_gather"
            | "row_scatter_gather"
            | "partial_output_all_to_all"
            | "kda_cp_state_exchange"
            | "moe_ep_reduce_scatter"
            | "broadcast"
            | "gather"
            | "scatter"
            | "send"
            | "recv"
            | "sparse_mla_shard_q"
    ) || kind.starts_with("p2p")
        || kind.starts_with("nccl")
        || kind.starts_with("comm")
}

/// A communication leaf that leaves the node: the `p2p_inter` kind or backend
/// (the cross-NVLink-domain NIC leg: PD KV transfer, cross-node PP, inter-domain
/// MoE dispatch), or a collective configured on a NIC fabric. Its link is not
/// the GPU's scale-up interconnect, and gpu/spec.json has no inter-node
/// bandwidth, so its R5 is its measured R4b.
pub(super) fn is_cross_node_communication(kind: &str, config: &Value) -> bool {
    if !is_communication_kind(kind) {
        return false;
    }
    kind == "p2p_inter"
        || config
            .get("backends")
            .and_then(Value::as_array)
            .is_some_and(|backends| backends.iter().any(|backend| backend == "p2p_inter"))
        || config
            .get("fabric")
            .and_then(Value::as_str)
            .is_some_and(|fabric| matches!(fabric, "infiniband" | "roce" | "ethernet"))
}

/// The caveat every fold consumer reports when the manifests hold cross-node
/// communication leaves, naming their kinds.
pub(super) fn cross_node_communication_caveat<'a>(
    manifests: impl IntoIterator<Item = &'a ManifestDoc>,
) -> Option<String> {
    let kinds: BTreeSet<&str> = manifests
        .into_iter()
        .flat_map(|doc| &doc.sections)
        .flat_map(|section| &section.manifest.slots)
        .filter(|leaf| is_cross_node_communication(&leaf.kind, &leaf.kernel_config))
        .map(|leaf| leaf.kind.as_str())
        .collect();
    (!kinds.is_empty()).then(|| {
        format!(
            "cross-node communication ({}): gpu/spec.json has no inter-node bandwidth, so \
             their R5 hardware limit is their R4b (best measured bus bandwidth) and their \
             hardware gap is zero",
            kinds.into_iter().collect::<Vec<_>>().join(", ")
        )
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;

    use super::{
        build_section_fold_plans, cap_at_spec, cross_node_communication_caveat,
        is_communication_kind, is_cross_node_communication, r3_uses_compute_throughput,
        sustained_rate,
    };
    use crate::optimality::achievable::AchievablePeaks;
    use crate::optimality::compute_dtype::ComputeDtypeFields;
    use crate::optimality::grid_peaks::{GridPeakCatalog, GridPeakRates};
    use crate::optimality::spec::GpuSpec;
    use crate::trace::manifest::{FlatCostNode, Manifest, ManifestDoc, ManifestSection};
    use cost_tree::LeafDesc;

    #[test]
    fn cross_node_communication_r5_is_its_measured_rate() {
        let leaf = |name: &str, kind: &str, config| LeafDesc {
            name: name.to_owned(),
            kind: kind.to_owned(),
            kernel_config: config,
        };
        let doc = ManifestDoc {
            sections: vec![ManifestSection {
                section: "iter".to_owned(),
                manifest: Manifest {
                    slots: vec![
                        leaf("kv_send", "p2p_inter", json!({"fabric": "infiniband"})),
                        leaf("tp_ar", "all_reduce", json!({"fabric": "nvlink"})),
                        leaf("dp_ar", "all_reduce", json!({"fabric": "roce"})),
                    ],
                    nodes: vec![
                        FlatCostNode::Sum { children: 1..4 },
                        FlatCostNode::Leaf(0),
                        FlatCostNode::Leaf(1),
                        FlatCostNode::Leaf(2),
                    ],
                    node_labels: vec![None; 4],
                    contention_rule: cost_tree::ContentionRule::CURRENT,
                    slot_origins: Vec::new(),
                },
            }],
        };
        let rates = |gbps| GridPeakRates {
            gbps,
            ..GridPeakRates::default()
        };
        let catalog = GridPeakCatalog::for_test(&[
            ("p2p_inter", json!({"fabric": "infiniband"}), rates(45.0)),
            ("all_reduce", json!({"fabric": "nvlink"}), rates(360.0)),
        ]);
        let mut spec = GpuSpec::default();
        spec.interconnect_one_way_gbps = 450.0;
        let manifests = BTreeMap::from([(("main".to_owned(), 0), doc)]);
        let (_, plans) = build_section_fold_plans(
            &manifests,
            &catalog,
            &AchievablePeaks::for_test(&[], 0.0),
            &spec,
            &ComputeDtypeFields::default(),
        );
        let plan = &plans[&("main".to_owned(), 0, "iter".to_owned())];
        // NIC leaves: R5 = R4b, the kind's best measured bus bandwidth.
        assert_eq!(plan.hardware_peak_gbps_by_slot[0], 45.0);
        assert_eq!(plan.achievable_peak_gbps_by_slot[0], 45.0);
        // NVLink stays at the one-way interconnect.
        assert_eq!(plan.hardware_peak_gbps_by_slot[1], 450.0);
        let caveat = cross_node_communication_caveat(manifests.values()).unwrap();
        assert!(caveat.contains("(all_reduce, p2p_inter)"), "{caveat}");
        assert!(is_cross_node_communication(
            "send",
            &json!({"backends": ["p2p_inter"]})
        ));
        assert!(!is_cross_node_communication(
            "mega_moe",
            &json!({"fabric": "infiniband"})
        ));
    }

    #[test]
    fn sustained_rates_sit_between_kernel_and_peak() {
        // Measured: capped at the peak rate.
        assert_eq!(sustained_rate(4_000.0, 6_600.0, 9_000.0), 4_000.0);
        assert_eq!(sustained_rate(7_000.0, 6_600.0, 9_000.0), 6_600.0);
        // No peak measured: the spec caps it.
        assert_eq!(sustained_rate(4_000.0, 0.0, 9_000.0), 4_000.0);
        // Not measured: R4a = R4b, so the power gap is zero.
        assert_eq!(sustained_rate(0.0, 6_600.0, 9_000.0), 6_600.0);
    }

    #[test]
    fn achievable_rates_never_exceed_the_spec_peak() {
        assert_eq!(cap_at_spec(8_400.0, 8_000.0), 8_000.0);
        assert_eq!(cap_at_spec(7_000.0, 8_000.0), 7_000.0);
        assert_eq!(cap_at_spec(7_000.0, 0.0), 7_000.0);
    }

    #[test]
    fn moe_exchange_is_communication_but_its_local_prepare_is_not() {
        assert!(is_communication_kind("moe_alltoall"));
        assert!(!is_communication_kind("moe_alltoall_prepare"));
    }

    #[test]
    fn naive_dp_ep_gather_and_scatter_are_communication() {
        for kind in [
            "fixed_collective",
            "moe_ep_all_gather",
            "moe_ep_quantized_all_gather",
            "moe_ep_reduce_scatter",
            "row_all_gather",
            "row_scatter_gather",
            "partial_output_all_to_all",
        ] {
            assert!(is_communication_kind(kind), "{kind}");
        }
    }

    #[test]
    fn kda_context_parallel_state_scan_is_communication() {
        assert!(is_communication_kind("kda_cp_state_exchange"));
    }

    #[test]
    fn shard_q_exchange_is_communication_and_fused_gemms_are_not() {
        assert!(is_communication_kind("sparse_mla_shard_q"));
        for kind in [
            "fused_ag_gemm",
            "cute_gemm_rs",
            "mega_moe",
            "mega_moe_relu2_postnorm",
        ] {
            assert!(!is_communication_kind(kind), "{kind}");
        }
    }

    #[test]
    fn fused_all_reduce_kinds_remain_communication() {
        assert!(is_communication_kind("all_reduce_fusion"));
        assert!(is_communication_kind("all_reduce_residual_rms_norm"));
    }

    #[test]
    fn r3_basis_follows_whether_the_grid_crosses_the_hardware_ridge() {
        assert!(r3_uses_compute_throughput(400.0, 700.0, false, 300.0));
        assert!(!r3_uses_compute_throughput(100.0, 700.0, false, 300.0));
        assert!(!r3_uses_compute_throughput(400.0, 0.0, true, 300.0));
    }
}
