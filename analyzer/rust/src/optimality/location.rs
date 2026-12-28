//! Strict semantic-work → exact CostTree-location attribution for one iteration.
//!
//! Mapping files are model-independent of simulator shapes: they connect stable
//! `model.work` semantic rows to versioned manifest location names. Attribution is
//! all-or-nothing so an arch change cannot silently turn missing necessary work into
//! zero. Communication leaves are exempt because necessary model work is local work.
//!
//! A pipeline-parallel arch's map covers the whole pipeline, while each stage
//! worker's manifest holds only its own layers' locations. A stage therefore uses
//! the one map of its arch that contains all of its locations, restricted to them;
//! its labeler rows are only the rows it owns, and the same strict check proves the
//! restricted rules consume exactly those.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use serde::de::DeserializeOwned;
use serde::Deserialize;

use super::call_locations::CallMaps;
use super::floors::{Floors, IterationLabel, SemanticWork, WorkerComposition};
use super::ladder::{
    KernelContribution, KernelLadder, KernelNecessaryWork, KernelRungs, NecessaryWorkPolicy,
};
use super::pipeline::read_pipeline_stages;
use super::prepare::KernelLocation;
use super::spec::GpuSpec;

#[derive(Clone, Debug, Deserialize)]
pub(super) struct LocationMap {
    pub(super) schema_version: u64,
    pub(super) mapping_id: String,
    pub(super) arch_types: Vec<String>,
    pub(super) locations: Vec<LocationRule>,
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct LocationRule {
    pub(super) location: String,
    /// The semantic rows it covers; empty states that it covers none.
    pub(super) semantics: Vec<String>,
}

#[derive(Deserialize)]
struct ParamsDocument {
    pools: BTreeMap<String, PoolParams>,
}

#[derive(Deserialize)]
struct PoolParams {
    groups: Vec<GroupParams>,
}

#[derive(Deserialize)]
struct GroupParams {
    arch: ArchParams,
}

#[derive(Deserialize)]
struct ArchParams {
    #[serde(rename = "type")]
    arch_type: String,
    #[serde(default)]
    fp8: bool,
}

struct PoolModelSpec {
    arch_type: String,
    /// The pool-wide precision rule that predates per-row `compute_dtype`.
    /// Used only for semantic rows whose labeler did not report a dtype.
    fallback_dtype: String,
}

/// Run-scoped semantic attribution inputs. Params and every mapping file are
/// parsed once, then reused across workers and exact-iteration projections.
pub(super) struct LocationCatalog {
    maps: Vec<LocationMap>,
    pool_specs: BTreeMap<String, PoolModelSpec>,
    /// Pools whose workers are pipeline stages ([`super::pipeline`]).
    pipelined_pools: BTreeSet<String>,
    /// The maps of workers whose tree was recorded, already joined with it.
    call_maps: CallMaps,
}

pub(super) struct LocationAttribution {
    pub(super) mapping_id: String,
}

#[derive(Clone, Copy, Default)]
struct NecessaryWork {
    flops: f64,
    bytes: f64,
    roofline_gpu_s: f64,
    /// Already divided by each row's own peak, because the rows behind one
    /// location need not share a precision.
    compute_gpu_s: f64,
}

impl LocationCatalog {
    pub(super) fn load(repo_root: &Path, log_dir: &Path) -> Result<Self> {
        let params: ParamsDocument =
            serde_json::from_slice(&std::fs::read(log_dir.join("raw/params.json"))?)
                .context("parse raw/params.json for semantic attribution")?;
        let mut pool_specs = BTreeMap::new();
        for (pool_tag, pool) in params.pools {
            let group = pool
                .groups
                .into_iter()
                .next()
                .with_context(|| format!("params has no group for pool {pool_tag:?}"))?;
            // The pool's precision is deliberately NOT preferred over the
            // labeler's per-row compute dtype, which is the only description
            // that survives a mixed-precision checkpoint. `arch.fp8` remains
            // only as the fallback for rows from pre-compute_dtype labelers.
            pool_specs.insert(
                pool_tag,
                PoolModelSpec {
                    arch_type: group.arch.arch_type,
                    fallback_dtype: if group.arch.fp8 { "fp8" } else { "bf16" }.to_owned(),
                },
            );
        }

        let directory = repo_root.join("model/work/location_maps");
        let mut maps = read_json_directory(&directory)?;
        maps.sort_by(|left: &LocationMap, right: &LocationMap| {
            left.mapping_id.cmp(&right.mapping_id)
        });
        let pipelined_pools = read_pipeline_stages(log_dir)?
            .into_keys()
            .map(|(pool_tag, _)| pool_tag)
            .collect();
        Ok(Self {
            maps,
            pool_specs,
            pipelined_pools,
            call_maps: CallMaps::default(),
        })
    }

    pub(super) fn with_call_maps(self, call_maps: CallMaps) -> Self {
        Self { call_maps, ..self }
    }

    /// A pool's arch type and every map written for it.
    pub(super) fn maps_of_pool(&self, pool_tag: &str) -> Result<(&str, Vec<&LocationMap>)> {
        let pool_spec = self
            .pool_specs
            .get(pool_tag)
            .with_context(|| format!("semantic attribution missing pool {pool_tag:?}"))?;
        let arch_type = pool_spec.arch_type.as_str();
        let maps = self
            .maps
            .iter()
            .filter(|map| map.arch_types.iter().any(|name| name == arch_type))
            .collect();
        Ok((arch_type, maps))
    }

    /// Add R6/R7 and per-location work to one typed ladder. The semantic label
    /// may describe an exact iteration or a saturated run aggregate. Mutation is
    /// transactional: every validation and reconciliation succeeds before the
    /// caller's ladder is replaced.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attribute_ladder(
        &self,
        pool_tag: &str,
        worker_id: u16,
        kernel_locations: &[KernelLocation],
        ladder: &mut KernelLadder,
        label: &IterationLabel,
        gpu_spec: GpuSpec,
        gpu_count: f64,
        policy: NecessaryWorkPolicy,
    ) -> Result<LocationAttribution> {
        self.attribute_label_refs(
            pool_tag,
            worker_id,
            kernel_locations,
            ladder,
            &[(label, 1)],
            gpu_spec,
            gpu_count,
            policy,
        )
    }

    /// Attribute a run-level worker composition. A batch-locked composition may
    /// contain many distinct iteration shapes with occurrence counts; saturated
    /// composition contains one already-normalized large-batch label.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn attribute_composed_ladder(
        &self,
        pool_tag: &str,
        worker_id: u16,
        kernel_locations: &[KernelLocation],
        ladder: &mut KernelLadder,
        composition: &WorkerComposition,
        gpu_spec: GpuSpec,
        gpu_count: f64,
        policy: NecessaryWorkPolicy,
    ) -> Result<LocationAttribution> {
        let label_refs: Vec<(&IterationLabel, u64)> = composition
            .labels
            .iter()
            .map(|weighted| (&weighted.label, weighted.occurrences))
            .collect();
        self.attribute_label_refs(
            pool_tag,
            worker_id,
            kernel_locations,
            ladder,
            &label_refs,
            gpu_spec,
            gpu_count,
            policy,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attribute_label_refs(
        &self,
        pool_tag: &str,
        worker_id: u16,
        kernel_locations: &[KernelLocation],
        ladder: &mut KernelLadder,
        labels: &[(&IterationLabel, u64)],
        gpu_spec: GpuSpec,
        gpu_count: f64,
        policy: NecessaryWorkPolicy,
    ) -> Result<LocationAttribution> {
        if labels.is_empty() {
            bail!("semantic attribution has no workload labels");
        }
        let pool_spec = self
            .pool_specs
            .get(pool_tag)
            .with_context(|| format!("semantic attribution missing pool {pool_tag:?}"))?;
        let location_map = &match self.call_maps.get(pool_tag, worker_id) {
            Some(call_map) => call_map?.clone(),
            None => select_location_map(
                &self.maps,
                &pool_spec.arch_type,
                kernel_locations,
                self.pipelined_pools.contains(pool_tag),
            )?,
        };
        let bandwidth_gbps = gpu_spec.mem_bandwidth_gbps;
        if bandwidth_gbps <= 0.0 {
            bail!("GPU spec lacks positive memory bandwidth");
        }

        let kind_by_location: BTreeMap<&str, &str> = kernel_locations
            .iter()
            .map(|location| (location.name.as_str(), location.kind.as_str()))
            .collect();
        let mut work_by_location: BTreeMap<&str, KernelNecessaryWork> = BTreeMap::new();
        let mut expected_floors = Floors::default();
        for (label, occurrences) in labels {
            validate_mapping(location_map, kernel_locations, &label.segments)?;
            let occurrence_scale = *occurrences as f64;
            expected_floors.fused += label.floors.fused * occurrence_scale;
            expected_floors.segmented += label.floors.segmented * occurrence_scale;
            let semantic_work: BTreeMap<&str, NecessaryWork> = label
                .segments
                .iter()
                .map(|segment| {
                    // Pre-compute_dtype labelers implied the pool's model dtype.
                    let dtype = segment
                        .compute_dtype
                        .as_deref()
                        .unwrap_or(&pool_spec.fallback_dtype);
                    let peak_tflops = gpu_spec.peak_tflops(dtype);
                    if peak_tflops <= 0.0 {
                        bail!(
                            "GPU spec lacks a positive {dtype} compute peak, needed by semantic row {:?}",
                            segment.name
                        );
                    }
                    Ok((
                        segment.name.as_str(),
                        NecessaryWork {
                            flops: segment.flops,
                            bytes: segment.bytes,
                            roofline_gpu_s: segment.necessary_gpu_s,
                            compute_gpu_s: segment.flops / (peak_tflops * 1e12),
                        },
                    ))
                })
                .collect::<Result<_>>()?;
            for rule in &location_map.locations {
                let work = rule.semantics.iter().try_fold(
                    NecessaryWork::default(),
                    |mut total, semantic| {
                        let row = semantic_work.get(semantic.as_str()).with_context(|| {
                            format!("mapped semantic row {semantic:?} is absent")
                        })?;
                        total.flops += row.flops;
                        total.bytes += row.bytes;
                        total.roofline_gpu_s += row.roofline_gpu_s;
                        total.compute_gpu_s += row.compute_gpu_s;
                        Ok::<_, anyhow::Error>(total)
                    },
                )?;
                let mut weighted_work = KernelNecessaryWork::from_rates_with_roofline(
                    rule.semantics.iter().cloned(),
                    work.flops,
                    work.bytes,
                    work.compute_gpu_s,
                    bandwidth_gbps,
                    work.roofline_gpu_s,
                    gpu_count,
                );
                weighted_work.scale(occurrence_scale);
                match work_by_location.entry(rule.location.as_str()) {
                    // Seed the location with this label's own roofline, which the
                    // fold above kept at per-semantic-row granularity. Folding it
                    // through the policy instead would re-fuse one label's rows
                    // into a single location roofline under `Saturated`, silently
                    // moving R6 toward R7 — and a saturated composition carries
                    // exactly one label, so that is pure loss.
                    Entry::Vacant(slot) => {
                        slot.insert(weighted_work);
                    }
                    // Later labels are separate iterations; how work combines
                    // across an iteration boundary *is* the policy's question.
                    Entry::Occupied(mut slot) => {
                        slot.get_mut().add_assign_for_policy(&weighted_work, policy)
                    }
                }
            }
        }
        // model.work leaves routed-expert calls to the run: each such location
        // keeps its own R5 (local part) as necessary work, in this ladder's mode.
        for kernel in &ladder.kernels {
            if kernel.rungs.routed.total() <= 0.0 {
                continue;
            }
            work_by_location
                .get_mut(kernel.name.as_str())
                .with_context(|| {
                    format!(
                        "routed-expert location {:?} has no semantic location rule",
                        kernel.name
                    )
                })?
                .add_routed(kernel.rungs.routed);
        }
        expected_floors.add_routed(ladder.routed_gpu_s());
        for work in work_by_location.values_mut() {
            work.set_worker_wall_time(gpu_count);
        }

        let mut attributed_ladder = ladder.clone();
        let existing_names: BTreeSet<String> = attributed_ladder
            .kernels
            .iter()
            .map(|kernel| kernel.name.clone())
            .collect();
        for rule in &location_map.locations {
            if !existing_names.contains(&rule.location)
                && work_by_location[rule.location.as_str()].necessary_gpu_s() > 0.0
            {
                attributed_ladder.kernels.push(KernelContribution {
                    name: rule.location.clone(),
                    kind: kind_by_location
                        .get(rule.location.as_str())
                        .copied()
                        .unwrap_or("unknown")
                        .to_string(),
                    is_comm: false,
                    rungs: KernelRungs::default(),
                    necessary_work: None,
                });
            }
        }
        for kernel in &mut attributed_ladder.kernels {
            kernel.necessary_work = if kernel.is_comm {
                Some(KernelNecessaryWork::zero())
            } else {
                work_by_location.remove(kernel.name.as_str())
            };
        }
        attributed_ladder.finalize_necessary_work(policy, Some(expected_floors.fused))?;
        let segmented_necessary_gpu_s = attributed_ladder
            .rungs
            .segmented_necessary
            .context("finalized ladder missing segmented floor")?;
        let scope_fused_necessary_gpu_s = attributed_ladder
            .rungs
            .scope_fused_necessary
            .context("finalized ladder missing fused floor")?;
        let tolerance = (expected_floors.segmented.abs() * 1e-7).max(1e-12);
        if (segmented_necessary_gpu_s - expected_floors.segmented).abs() > tolerance
            || (scope_fused_necessary_gpu_s - expected_floors.fused).abs() > tolerance
        {
            bail!(
                "mapped location floors ({segmented_necessary_gpu_s}, {scope_fused_necessary_gpu_s}) do not reconcile with semantic floors ({}, {})",
                expected_floors.segmented,
                expected_floors.fused
            );
        }
        *ladder = attributed_ladder;

        Ok(LocationAttribution {
            mapping_id: location_map.mapping_id.clone(),
        })
    }
}

/// Every `*.json` of a directory.
pub(super) fn read_json_directory<T: DeserializeOwned>(directory: &Path) -> Result<Vec<T>> {
    let mut documents = Vec::new();
    for entry in std::fs::read_dir(directory)
        .with_context(|| format!("read directory {}", directory.display()))?
    {
        let path = entry?.path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
            continue;
        }
        documents.push(
            serde_json::from_slice(&std::fs::read(&path)?)
                .with_context(|| format!("parse {}", path.display()))?,
        );
    }
    Ok(documents)
}

/// The one map of `arch_type` whose locations are exactly the worker's
/// non-communication locations. A pipeline stage instead takes the one map whose
/// locations include all of its own, restricted to those rows.
fn select_location_map(
    maps: &[LocationMap],
    arch_type: &str,
    kernel_locations: &[KernelLocation],
    pipeline_stage: bool,
) -> Result<LocationMap> {
    let expected_locations: BTreeSet<&str> = kernel_locations
        .iter()
        .filter(|location| !location.is_communication)
        .map(|location| location.name.as_str())
        .collect();
    let matches: Vec<&LocationMap> = maps
        .iter()
        .filter(|location_map| {
            location_map
                .arch_types
                .iter()
                .any(|candidate| candidate == arch_type)
        })
        .filter(|location_map| {
            let mapped: BTreeSet<&str> = location_map
                .locations
                .iter()
                .map(|rule| rule.location.as_str())
                .collect();
            if pipeline_stage {
                mapped.is_superset(&expected_locations)
            } else {
                mapped == expected_locations
            }
        })
        .collect();
    match matches.as_slice() {
        [location_map] => {
            let mut location_map = (*location_map).clone();
            location_map
                .locations
                .retain(|rule| expected_locations.contains(rule.location.as_str()));
            Ok(location_map)
        }
        [] => Err(anyhow!(
            "no semantic location map matches arch type {arch_type:?} and its exact manifest locations"
        )),
        _ => Err(anyhow!(
            "multiple semantic location maps match arch type {arch_type:?} and its exact manifest locations: {:?}",
            matches
                .iter()
                .map(|location_map| location_map.mapping_id.as_str())
                .collect::<Vec<_>>()
        )),
    }
}

pub(super) fn validate_mapping(
    location_map: &LocationMap,
    kernel_locations: &[KernelLocation],
    segments: &[SemanticWork],
) -> Result<()> {
    if location_map.schema_version != 1 {
        bail!(
            "unsupported location-map schema {}",
            location_map.schema_version
        );
    }
    let expected_locations: BTreeSet<&str> = kernel_locations
        .iter()
        .filter(|location| !location.is_communication)
        .map(|location| location.name.as_str())
        .collect();
    let mapped_locations: BTreeSet<&str> = location_map
        .locations
        .iter()
        .map(|rule| rule.location.as_str())
        .collect();
    if expected_locations != mapped_locations {
        bail!(
            "location map mismatch; missing={:?}, extra={:?}",
            expected_locations
                .difference(&mapped_locations)
                .collect::<Vec<_>>(),
            mapped_locations
                .difference(&expected_locations)
                .collect::<Vec<_>>()
        );
    }
    if mapped_locations.len() != location_map.locations.len() {
        bail!("location map contains duplicate location rows");
    }
    let expected_semantics: BTreeSet<&str> = segments
        .iter()
        .map(|segment| segment.name.as_str())
        .collect();
    let mapped_semantics: Vec<&str> = location_map
        .locations
        .iter()
        .flat_map(|rule| rule.semantics.iter().map(String::as_str))
        .collect();
    let unique_semantics: BTreeSet<&str> = mapped_semantics.iter().copied().collect();
    if unique_semantics.len() != mapped_semantics.len() {
        bail!("location map consumes a semantic row more than once");
    }
    if expected_semantics != unique_semantics {
        bail!(
            "semantic map mismatch; missing={:?}, extra={:?}",
            expected_semantics
                .difference(&unique_semantics)
                .collect::<Vec<_>>(),
            unique_semantics
                .difference(&expected_semantics)
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::fold::RoutedWork;
    use super::super::levels::BaseRungs;
    use super::super::FOLD_RUNGS;
    use super::*;

    fn location(name: &str) -> KernelLocation {
        KernelLocation {
            name: name.to_string(),
            kind: "single_gemm".to_string(),
            is_communication: false,
        }
    }

    fn segment(name: &str) -> SemanticWork {
        SemanticWork {
            name: name.to_string(),
            flops: 1.0,
            bytes: 2.0,
            necessary_gpu_s: 2.0,
            compute_dtype: Some("bf16".to_string()),
        }
    }

    #[test]
    fn mapping_requires_exact_location_and_semantic_coverage() {
        let complete = LocationMap {
            schema_version: 1,
            mapping_id: "test".to_string(),
            arch_types: vec!["test".to_string()],
            locations: vec![LocationRule {
                location: "model.gemm".to_string(),
                semantics: vec!["gemm".to_string()],
            }],
        };
        assert!(validate_mapping(&complete, &[location("model.gemm")], &[segment("gemm")]).is_ok());

        let duplicate_semantic = LocationMap {
            locations: vec![
                LocationRule {
                    location: "model.gemm".to_string(),
                    semantics: vec!["gemm".to_string()],
                },
                LocationRule {
                    location: "model.norm".to_string(),
                    semantics: vec!["gemm".to_string()],
                },
            ],
            ..complete
        };
        assert!(validate_mapping(
            &duplicate_semantic,
            &[location("model.gemm"), location("model.norm")],
            &[segment("gemm")],
        )
        .is_err());
    }

    /// One semantic row whose two roofline terms are set independently, so a
    /// test can make a location hold both a compute-bound and a memory-bound row.
    fn bounded_segment(name: &str, flops: f64, bytes: f64, necessary_gpu_s: f64) -> SemanticWork {
        SemanticWork {
            name: name.to_string(),
            flops,
            bytes,
            necessary_gpu_s,
            compute_dtype: Some("bf16".to_string()),
        }
    }

    /// R6 is per-segment necessary work. A location that maps several semantic
    /// rows must therefore SUM their rooflines, not re-fuse them into one — the
    /// difference is exactly the fusion chunk that separates R6 from R7, and
    /// folding it in here would silently move R6 down toward R7. A saturated
    /// composition carries a single label, so the policy's cross-iteration
    /// re-fusion must not reach this seeding step.
    #[test]
    fn a_location_holding_both_bounds_keeps_its_per_segment_rooflines() {
        // 1000 TFLOP/s and 1000 GB/s: compute = flops / 1e15, memory = bytes / 1e12.
        let gpu_spec = GpuSpec::for_test(1000.0, 1000.0);
        let label = IterationLabel {
            floors: Floors {
                // Σ_seg max(compute, memory) = 2 + 2; one roofline over both = max(3, 3).
                fused: 3.0,
                segmented: 4.0,
            },
            segments: vec![
                bounded_segment("gemm", 2e15, 1e12, 2.0),
                bounded_segment("norm", 1e15, 2e12, 2.0),
            ],
        };
        let catalog = LocationCatalog {
            maps: vec![LocationMap {
                schema_version: 1,
                mapping_id: "test".to_string(),
                arch_types: vec!["test_arch".to_string()],
                locations: vec![LocationRule {
                    location: "unified.fused".to_string(),
                    semantics: vec!["gemm".to_string(), "norm".to_string()],
                }],
            }],
            pool_specs: BTreeMap::from([(
                "unified".to_string(),
                PoolModelSpec {
                    arch_type: "test_arch".to_string(),
                    fallback_dtype: "bf16".to_string(),
                },
            )]),
            pipelined_pools: BTreeSet::new(),
            call_maps: CallMaps::default(),
        };
        let rungs_gpu_ms = BaseRungs {
            real: 10_000.0,
            busy: 10_000.0,
            balanced: 10_000.0,
            per_config_best: 9_000.0,
            sustained_limit: 8_700.0,
            achievable_limit: 8_500.0,
            hardware_limit: 8_000.0,
            routing_imbalance: 0.0,
        };
        let mut ladder = KernelLadder::worker(
            "unified",
            0,
            &rungs_gpu_ms,
            vec![KernelContribution {
                name: "unified.fused".to_string(),
                kind: "single_gemm".to_string(),
                is_comm: false,
                rungs: KernelRungs::from_gpu_ms([
                    10_000.0, 9_000.0, 8_700.0, 8_500.0, 8_000.0,
                ]),
                necessary_work: None,
            }],
        );

        catalog
            .attribute_ladder(
                "unified",
                0,
                &[location("unified.fused")],
                &mut ladder,
                &label,
                gpu_spec,
                1.0,
                NecessaryWorkPolicy::Saturated {
                    replication_factor: 1,
                },
            )
            .expect("saturated attribution reconciles with the labeler floors");

        assert_eq!(ladder.rungs.segmented_necessary, Some(4.0));
        assert_eq!(ladder.rungs.scope_fused_necessary, Some(3.0));
        assert_eq!(ladder.special_chunks.fusion, Some(1.0));
    }

    /// model.work leaves routed-expert calls to the run: the location keeps
    /// its own routed R5 share as necessary work, and both floors grow by it.
    #[test]
    fn a_routed_expert_location_adds_its_own_work_to_both_floors() {
        let gpu_spec = GpuSpec::for_test(1000.0, 1000.0);
        let label = IterationLabel {
            floors: Floors {
                fused: 1.0,
                segmented: 1.0,
            },
            segments: vec![
                bounded_segment("router", 0.0, 1e12, 1.0),
                bounded_segment("experts", 0.0, 0.0, 0.0),
            ],
        };
        let catalog = LocationCatalog {
            maps: vec![LocationMap {
                schema_version: 1,
                mapping_id: "test".to_string(),
                arch_types: vec!["test_arch".to_string()],
                locations: vec![
                    LocationRule {
                        location: "moe.router".to_string(),
                        semantics: vec!["router".to_string()],
                    },
                    LocationRule {
                        location: "moe.experts".to_string(),
                        semantics: vec!["experts".to_string()],
                    },
                ],
            }],
            pool_specs: BTreeMap::from([(
                "unified".to_string(),
                PoolModelSpec {
                    arch_type: "test_arch".to_string(),
                    fallback_dtype: "bf16".to_string(),
                },
            )]),
            pipelined_pools: BTreeSet::new(),
            call_maps: CallMaps::default(),
        };
        let kernel = |name: &str, hardware_ms: f64, routed: RoutedWork| KernelContribution {
            name: name.to_string(),
            kind: "single_gemm".to_string(),
            is_comm: false,
            rungs: KernelRungs::from_gpu_ms([hardware_ms; FOLD_RUNGS]).with_routed(routed),
            necessary_work: None,
        };
        let rungs_gpu_ms = BaseRungs {
            real: 6_000.0,
            busy: 6_000.0,
            balanced: 6_000.0,
            per_config_best: 6_000.0,
            sustained_limit: 6_000.0,
            achievable_limit: 6_000.0,
            hardware_limit: 6_000.0,
            routing_imbalance: 0.0,
        };
        let mut ladder = KernelLadder::worker(
            "unified",
            0,
            &rungs_gpu_ms,
            vec![
                kernel("moe.router", 1_000.0, RoutedWork::default()),
                kernel(
                    "moe.experts",
                    5_000.0,
                    RoutedWork {
                        compute: 0.0,
                        memory: 5.0,
                    },
                ),
            ],
        );

        catalog
            .attribute_ladder(
                "unified",
                0,
                &[location("moe.router"), location("moe.experts")],
                &mut ladder,
                &label,
                gpu_spec,
                1.0,
                NecessaryWorkPolicy::BatchLocked,
            )
            .expect("routed work reconciles with the floors it adds to");

        assert_eq!(ladder.rungs.segmented_necessary, Some(6.0));
        assert_eq!(ladder.rungs.scope_fused_necessary, Some(6.0));
        let experts = ladder
            .kernels
            .iter()
            .find(|kernel| kernel.name == "moe.experts")
            .and_then(|kernel| kernel.necessary_work.as_ref())
            .unwrap();
        assert_eq!(experts.necessary_gpu_s(), 5.0);
        assert_eq!(experts.memory_gpu_s, 5.0);
    }

    #[test]
    fn map_selection_disambiguates_layouts_that_share_an_arch_type() {
        let maps = vec![
            LocationMap {
                schema_version: 1,
                mapping_id: "unified".to_string(),
                arch_types: vec!["llama3_dense".to_string()],
                locations: vec![LocationRule {
                    location: "unified.gemm".to_string(),
                    semantics: vec!["gemm".to_string()],
                }],
            },
            LocationMap {
                schema_version: 1,
                mapping_id: "pd".to_string(),
                arch_types: vec!["llama3_dense".to_string()],
                locations: vec![LocationRule {
                    location: "pd.gemm".to_string(),
                    semantics: vec!["gemm".to_string()],
                }],
            },
        ];

        let selected =
            select_location_map(&maps, "llama3_dense", &[location("pd.gemm")], false).unwrap();
        assert_eq!(selected.mapping_id, "pd");
    }

    /// A PP map lists the whole pipeline; each stage manifest holds its own part.
    #[test]
    fn a_pipeline_stage_uses_its_part_of_the_whole_pipeline_map() {
        let rule = |location: &str, semantics: &[&str]| LocationRule {
            location: location.to_string(),
            semantics: semantics.iter().map(|name| name.to_string()).collect(),
        };
        let maps = vec![LocationMap {
            schema_version: 1,
            mapping_id: "pp".to_string(),
            arch_types: vec!["pp_arch".to_string()],
            locations: vec![
                rule("pp.embedding", &["embedding"]),
                rule("pp.layer.gemm", &["layer.gemm"]),
                rule("pp.lm_head", &["lm_head"]),
            ],
        }];
        let first_stage = [location("pp.embedding"), location("pp.layer.gemm")];

        let selected = select_location_map(&maps, "pp_arch", &first_stage, true).unwrap();
        let locations: Vec<&str> = selected
            .locations
            .iter()
            .map(|rule| rule.location.as_str())
            .collect();
        assert_eq!(locations, ["pp.embedding", "pp.layer.gemm"]);
        // The restricted rules must consume exactly the stage's own rows.
        assert!(validate_mapping(
            &selected,
            &first_stage,
            &[segment("embedding"), segment("layer.gemm")]
        )
        .is_ok());
        assert!(validate_mapping(
            &selected,
            &first_stage,
            &[
                segment("embedding"),
                segment("layer.gemm"),
                segment("lm_head")
            ]
        )
        .is_err());
        // A worker that is not a stage still needs the exact location set.
        assert!(select_location_map(&maps, "pp_arch", &first_stage, false).is_err());
        // A stage running a location the map lacks has no map.
        assert!(select_location_map(&maps, "pp_arch", &[location("pp.other")], true).is_err());
    }
}
