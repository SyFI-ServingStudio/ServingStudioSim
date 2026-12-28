//! Offline optimality for one CostTree subtree.
//!
//! This stays separate from the run-level ladder. A selected subtree has a
//! measured wall fold and a hardware roofline, but it does not have the
//! run-wide scheduler, load-balance, communication, or batching context needed
//! to publish those global rungs. Semantic R6/R7 is enabled only after the
//! exact location map and independent model.work label both reconcile.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use datafusion::prelude::SessionContext;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::io::{
    read_cost_manifests, read_run_meta, report_path, resolve_worker_gpu_counts, write_json,
    SCHEMA_VERSION,
};
use crate::kernel_query::repo_root;
use crate::session::{col, collect, require_columns, value_f32_list, value_f64, value_string};
use crate::trace::manifest::{
    Attribution, FlatCostNode, Manifest, ManifestDoc, ManifestSection, RankFold, TieBreak,
};

use super::achievable;
use super::call_locations;
use super::compute_dtype::ComputeDtypeFields;
use super::floors::{self, SemanticWork};
use super::fold;
use super::grid_peaks;
use super::location::LocationMap;
use super::pipeline;
use super::prepare::{self, is_communication_kind, SectionFoldPlan};
use super::spec::{load_gpu_spec, GpuSpec};
use super::{
    FLOORS_TARGET_SAMPLED_ITERS, FLOORS_TARGET_SAMPLED_PREFILL_ITERS, FOLD_RUNGS,
    UNLOCKED_ITERATION_REPLICATION_FACTOR,
};

type WorkerKey = (String, u16);
type OccurrenceKey = (String, u16, String);

#[derive(Clone, Debug)]
struct ParsedPath {
    section: Option<String>,
    ordinals: Vec<usize>,
}

#[derive(Clone, Debug)]
struct ParsedLabel {
    section: Option<String>,
    label: String,
}

#[derive(Clone, Debug)]
struct Selector {
    raw_path: Option<String>,
    raw_label: Option<String>,
    path: Option<ParsedPath>,
    label: Option<ParsedLabel>,
}

impl Selector {
    fn parse(path: Option<&str>, label: Option<&str>) -> Result<Self> {
        if path.is_none() && label.is_none() {
            bail!("one CostTree selector is required: pass --path and/or --label");
        }
        Ok(Self {
            raw_path: path.map(str::to_owned),
            raw_label: label.map(str::to_owned),
            path: path.map(parse_path).transpose()?,
            label: label.map(parse_label).transpose()?,
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct NodeSignature {
    section: String,
    path: Vec<usize>,
    kind: String,
    label: Option<String>,
    leaves: Vec<String>,
}

#[derive(Clone, Debug)]
struct NodeMatch {
    section: String,
    node_idx: usize,
    ancestor_scale: f64,
    signature: NodeSignature,
}

#[derive(Clone, Debug)]
struct Occurrence {
    worker: WorkerKey,
    section: String,
    node_idx: usize,
    ancestor_scale: f64,
}

#[derive(Debug)]
struct Selection {
    occurrences: Vec<Occurrence>,
    occurrence_index: HashMap<OccurrenceKey, usize>,
    signature: NodeSignature,
}

#[derive(Clone, Debug)]
struct ScopeRow {
    slot_time_ms: Vec<f64>,
    slot_flops: Vec<f64>,
    slot_bytes: Vec<f64>,
    /// Per-slot routing imbalance; empty when no leaf of the row reports one.
    slot_routing_imbalance_ms: Vec<f64>,
}

#[derive(Clone, Debug)]
struct HardwareRef {
    requested_name: String,
    canonical_name: String,
    spec: GpuSpec,
}

#[derive(Clone, Debug)]
struct HardwareInputs {
    by_worker: HashMap<WorkerKey, Option<HardwareRef>>,
    gpu_counts: HashMap<WorkerKey, f64>,
    defaulted_gpu_count: bool,
    params: Option<ParamsDocument>,
}

#[derive(Clone, Debug, Deserialize)]
struct ParamsDocument {
    #[serde(default)]
    pools: BTreeMap<String, PoolParams>,
}

#[derive(Clone, Debug, Deserialize)]
struct PoolParams {
    #[serde(default)]
    groups: Vec<GroupParams>,
}

#[derive(Clone, Debug, Deserialize)]
struct GroupParams {
    arch: ArchParams,
    #[serde(default)]
    gpu: Option<String>,
}

#[derive(Clone, Debug, Deserialize)]
struct ArchParams {
    #[serde(rename = "type")]
    arch_type: String,
    #[serde(default)]
    fp8: bool,
}

#[derive(Clone, Debug, Deserialize)]
struct PoolSpec {
    arch_type: String,
    dtype: String,
}

/// `[R0, R1, R2, R3, R4a, R4b, R5]`, the whole-run ladder's rungs.
const LADDER_RUNGS: usize = 7;

#[derive(Clone, Debug, Default)]
struct MeasuredScope {
    /// GPU-seconds per rung, in [`LADDER_RUNGS`] order.
    rungs_gpu_s: [f64; LADDER_RUNGS],
    /// Communication leaves in the scope (the whole-run classifier); every rung
    /// limits their bytes by a link rate, and R6/R7 count them as unnecessary.
    communication_leaves: BTreeSet<String>,
    /// The routed-expert calls' own work in the scope (GPU-seconds): their local
    /// R5, which R6/R7 count as necessary as is.
    routed_gpu_s: f64,
    rows: u64,
}

/// The selected workers' fold plans: the same per-slot rate ceilings the
/// whole-run ladder folds, keyed `(pool_tag, worker_id, section)`.
struct ScopeFoldPlans {
    by_section: HashMap<OccurrenceKey, SectionFoldPlan>,
    bandwidth_gbps_by_worker: HashMap<WorkerKey, f64>,
    grid_peaks_source: String,
    achievable_peaks_sources: BTreeSet<String>,
    /// Inputs a plan fell back on, as the whole-run ladder words them.
    caveats: Vec<String>,
    /// Why routed-expert leaves could not be identified (R6/R7 are then
    /// unavailable rather than missing their work).
    routed_experts_error: Option<String>,
}

#[derive(Clone, Debug)]
struct SemanticFloors {
    r6_gpu_s: f64,
    r7_gpu_s: f64,
    mapping_ids: BTreeSet<String>,
    semantic_names: BTreeSet<String>,
}

#[derive(Debug, Serialize)]
pub(crate) struct ScopedReport {
    schema_version: u32,
    report_type: &'static str,
    log_dir: String,
    selection: SelectionReport,
    rungs: BTreeMap<String, RungReport>,
    omitted_rungs: Vec<OmittedRung>,
    provenance: Value,
}

#[derive(Debug, Serialize)]
struct SelectionReport {
    selector: SelectorReport,
    section: String,
    canonical_path: String,
    node_kind: String,
    node_label: Option<String>,
    matched_manifest_workers: usize,
    matched_cost_log_rows: u64,
    descendant_leaves: Vec<String>,
}

#[derive(Debug, Serialize)]
struct SelectorReport {
    path: Option<String>,
    label: Option<String>,
}

#[derive(Debug, Serialize)]
struct RungReport {
    value_gpu_seconds: f64,
    unit: &'static str,
    definition: String,
}

#[derive(Debug, Serialize)]
struct OmittedRung {
    rung: &'static str,
    reason: String,
}

/// Run the standalone analyze optimality-scoped command.
pub(crate) async fn run_scoped(
    ctx: &SessionContext,
    log_dir: &Path,
    path: Option<&str>,
    label: Option<&str>,
    lock_batch_size: bool,
) -> Result<()> {
    let (report, slug) = compute_scoped(ctx, log_dir, path, label, lock_batch_size).await?;
    write_json(
        &report_path(log_dir, &format!("optimality_scoped_{slug}.json")),
        &report,
    )
}

/// Compute the scoped report without writing any file. Shared by the CLI
/// (which persists it under `reports/`) and the analyzer service endpoint
/// (which must stay read-only against the run directory).
pub(crate) async fn compute_scoped(
    ctx: &SessionContext,
    log_dir: &Path,
    path: Option<&str>,
    label: Option<&str>,
    lock_batch_size: bool,
) -> Result<(ScopedReport, String)> {
    let selector = Selector::parse(path, label)?;
    let registered = crate::session::register_cost_log(ctx, log_dir).await?;
    if !registered {
        bail!(
            "cost_log/ is missing under {}; cannot analyze a scope",
            log_dir.display()
        );
    }
    require_columns(
        ctx,
        "cost_log",
        &[
            "pool_tag",
            "worker_id",
            "section",
            "slot_time_ms",
            "slot_flops",
            "slot_bytes",
        ],
    )
    .await?;

    let manifests = read_cost_manifests(log_dir)?;
    let selection = resolve_selection(&selector, &manifests)?;
    let hardware = load_hardware_inputs(log_dir, &selection);
    let plans = build_scope_fold_plans(log_dir, &selection, &manifests, &hardware);
    let mut measured = measure_scope(
        ctx,
        &selection,
        &manifests,
        &hardware,
        &plans,
        lock_batch_size,
    )
    .await?;
    // A sampled cost log (`io.cost_log_mode: stride`) holds 1 in N iterations;
    // every GPU-second rung below sums logged rows, so each stands for N.
    let coverage = crate::io::read_cost_log_coverage(log_dir);
    for value in &mut measured.rungs_gpu_s {
        *value *= coverage.weight();
    }

    let mut rungs = BTreeMap::new();
    for ((name, definition), value) in ladder_definitions(lock_batch_size)
        .into_iter()
        .zip(measured.rungs_gpu_s)
    {
        rungs.insert(
            name.to_owned(),
            RungReport {
                value_gpu_seconds: value,
                unit: "GPU-seconds",
                definition,
            },
        );
    }
    let mut omitted_rungs = Vec::new();
    let fused_communication = fused_communication_leaves(&selection, &manifests);

    let semantic_result = match &plans.routed_experts_error {
        Some(error) => Err(anyhow!("routed-expert kinds unavailable ({error})")),
        None => compute_semantic_floors(
            ctx,
            log_dir,
            &selection,
            &manifests,
            &hardware,
            lock_batch_size,
        )
        .await
        // model.work leaves routed-expert calls to the run: their own work,
        // measured like R5 and stride-weighted like it, adds to both floors.
        .map(|mut floors| {
            let routed_gpu_s = measured.routed_gpu_s * coverage.weight();
            floors.r6_gpu_s += routed_gpu_s;
            floors.r7_gpu_s += routed_gpu_s;
            floors
        }),
    };
    let semantic_provenance;
    match semantic_result {
        // R6/R7 need no weight here: the labels already cover the whole run
        // (saturated labels scale the workload by the stride; locked labels
        // anchor their sampled shapes to the exact iteration count).
        Ok(floors) => {
            rungs.insert(
                "r6_segmented_necessary".to_owned(),
                RungReport {
                    value_gpu_seconds: floors.r6_gpu_s,
                    unit: "GPU-seconds",
                    definition:
                        "sum of per-semantic model.work hardware rooflines in the selected scope, plus the routed-expert calls' own R5 (local work; KernelDoc.routed_experts)"
                            .to_owned(),
                },
            );
            rungs.insert(
                "r7_scope_fused_necessary".to_owned(),
                RungReport {
                    value_gpu_seconds: floors.r7_gpu_s,
                    unit: "GPU-seconds",
                    definition: "one hardware roofline over selected model.work FLOPs and bytes, plus the routed-expert calls' own R5 (local work; KernelDoc.routed_experts)"
                        .to_owned(),
                },
            );
            semantic_provenance = json!({
                "status": "reconciled",
                "mapping_ids": floors.mapping_ids,
                "semantic_names": floors.semantic_names,
                "basis": "model.work full-work semantic segments mapped to exact CostTree locations; CostTree Scale is already represented by those segments and is not applied again"
            });
        }
        Err(error) => {
            let reason = format!("semantic scope unavailable: {error:#}");
            omitted_rungs.push(OmittedRung {
                rung: "r6_segmented_necessary",
                reason: reason.clone(),
            });
            omitted_rungs.push(OmittedRung {
                rung: "r7_scope_fused_necessary",
                reason,
            });
            semantic_provenance = json!({"status": "omitted", "reason": error.to_string()});
        }
    }

    let signature = &selection.signature;
    let report = ScopedReport {
        schema_version: SCHEMA_VERSION,
        report_type: "optimality_scoped_v1",
        log_dir: log_dir.display().to_string(),
        selection: SelectionReport {
            selector: SelectorReport {
                path: selector.raw_path.clone(),
                label: selector.raw_label.clone(),
            },
            section: signature.section.clone(),
            canonical_path: canonical_path(signature),
            node_kind: signature.kind.clone(),
            node_label: signature.label.clone(),
            matched_manifest_workers: selection.occurrences.len(),
            matched_cost_log_rows: measured.rows,
            descendant_leaves: signature.leaves.clone(),
        },
        rungs,
        omitted_rungs,
        provenance: json!({
            "cost_log": ["slot_time_ms", "slot_flops", "slot_bytes"],
            "cost_manifest": "raw/cost_manifest/worker_<pool>_<worker>.json",
            "hardware": {
                "source": "gpu/spec.json",
                "gpu_names": hardware_gpu_names(&hardware),
                "gpu_count_source": if hardware.defaulted_gpu_count { "default_one" } else { "run_meta.workers[].gpu_ids or prediction.meta.gpu_count" }
            },
            "semantic": semantic_provenance,
            "batch_size_locked": lock_batch_size,
            "grid_peaks_source": plans.grid_peaks_source,
            "achievable_peaks_sources": plans.achievable_peaks_sources,
            "caveats": plans.caveats,
            "communication_leaves": {
                "leaves": measured.communication_leaves,
                "definition": "selected leaves the whole-run ladder classifies as communication; their resource is the network: each rung limits their bytes (moved per GPU) by a link rate, R4a/R4b at the kind's best measured bus bandwidth and R5 at the one-way interconnect (cross-node: at R4b), and R6/R7 count them as unnecessary work"
            },
            "fused_communication_leaves": fused_communication,
            "cost_log_sampling": coverage.sampling_note(),
        }),
    };

    let slug = report_slug(&selector, signature);
    Ok((report, slug))
}

fn parse_path(raw: &str) -> Result<ParsedPath> {
    let raw = raw.trim();
    if raw.is_empty() {
        bail!("CostTree path cannot be empty");
    }
    let components: Vec<&str> = raw.split('/').collect();
    if components.iter().any(|component| component.is_empty()) {
        bail!("invalid CostTree path {raw:?}: empty path component");
    }
    let mut section = None;
    let mut start = 0;
    if components[0] != "root" && components[0].parse::<usize>().is_err() {
        section = Some(components[0].to_owned());
        start = 1;
    }
    let mut ordinals = Vec::new();
    for component in &components[start..] {
        if *component == "root" && ordinals.is_empty() {
            continue;
        }
        let ordinal = component.parse::<usize>().with_context(|| {
            format!("invalid CostTree path {raw:?}: {component:?} is not a child ordinal")
        })?;
        ordinals.push(ordinal);
    }
    Ok(ParsedPath { section, ordinals })
}

fn parse_label(raw: &str) -> Result<ParsedLabel> {
    if raw.is_empty() {
        bail!("CostTree label cannot be empty");
    }
    let (section, label) = match raw.split_once("::") {
        Some((section, label)) => {
            if section.is_empty() || label.is_empty() {
                bail!("qualified CostTree label must be section::exact label");
            }
            (Some(section.to_owned()), label.to_owned())
        }
        None => (None, raw.to_owned()),
    };
    Ok(ParsedLabel { section, label })
}

fn resolve_selection(
    selector: &Selector,
    manifests: &BTreeMap<WorkerKey, ManifestDoc>,
) -> Result<Selection> {
    let mut occurrences = Vec::new();
    let mut expected_signature = None;
    for (worker, doc) in manifests {
        let matches = resolve_in_doc(selector, doc).with_context(|| {
            format!(
                "resolve CostTree selector for worker {}/{}",
                worker.0, worker.1
            )
        })?;
        if matches.is_empty() {
            continue;
        }
        if matches.len() != 1 {
            bail!(
                "CostTree selector matched {} nodes for worker {}/{}; use a section-qualified selector",
                matches.len(),
                worker.0,
                worker.1
            );
        }
        let matched = matches.into_iter().next().unwrap();
        if let Some(expected) = &expected_signature {
            if expected != &matched.signature {
                bail!(
                    "CostTree selector is ambiguous across workers: {} does not match the first node signature",
                    canonical_path(&matched.signature)
                );
            }
        } else {
            expected_signature = Some(matched.signature.clone());
        }
        occurrences.push(Occurrence {
            worker: worker.clone(),
            section: matched.section,
            node_idx: matched.node_idx,
            ancestor_scale: matched.ancestor_scale,
        });
    }
    let signature = expected_signature
        .ok_or_else(|| anyhow!("CostTree selector matched no node in any cost manifest"))?;
    let mut occurrence_index = HashMap::new();
    for (index, occurrence) in occurrences.iter().enumerate() {
        let key = (
            occurrence.worker.0.clone(),
            occurrence.worker.1,
            occurrence.section.clone(),
        );
        if occurrence_index.insert(key, index).is_some() {
            bail!("CostTree selector matched duplicate worker/section occurrence");
        }
    }
    Ok(Selection {
        occurrences,
        occurrence_index,
        signature,
    })
}

fn resolve_in_doc(selector: &Selector, doc: &ManifestDoc) -> Result<Vec<NodeMatch>> {
    for section in &doc.sections {
        validate_manifest(&section.manifest)
            .with_context(|| format!("validate CostTree section {:?}", section.section))?;
    }
    let path_matches = selector
        .path
        .as_ref()
        .map(|path| resolve_path(doc, path))
        .transpose()?
        .unwrap_or_default();
    let label_matches = selector
        .label
        .as_ref()
        .map(|label| resolve_label(doc, label))
        .transpose()?
        .unwrap_or_default();

    match (selector.path.is_some(), selector.label.is_some()) {
        (true, true) => {
            if path_matches.len() > 1 || label_matches.len() > 1 {
                bail!("path and label selectors are individually ambiguous in this manifest");
            }
            match (path_matches.first(), label_matches.first()) {
                (Some(path_match), Some(label_match))
                    if path_match.signature == label_match.signature =>
                {
                    Ok(vec![path_match.clone()])
                }
                (Some(_), Some(_)) => {
                    bail!("--path and --label resolve to different CostTree nodes")
                }
                _ => Ok(Vec::new()),
            }
        }
        (true, false) => Ok(path_matches),
        (false, true) => Ok(label_matches),
        (false, false) => unreachable!(),
    }
}

fn resolve_path(doc: &ManifestDoc, path: &ParsedPath) -> Result<Vec<NodeMatch>> {
    let mut matches = Vec::new();
    for section in &doc.sections {
        if path
            .section
            .as_deref()
            .is_some_and(|expected| expected != section.section)
        {
            continue;
        }
        if let Some(matched) = resolve_path_in_section(section, &path.ordinals)? {
            matches.push(matched);
        }
    }
    Ok(matches)
}

fn resolve_path_in_section(
    section: &ManifestSection,
    ordinals: &[usize],
) -> Result<Option<NodeMatch>> {
    let manifest = &section.manifest;
    if manifest.nodes.is_empty() {
        return Ok(None);
    }
    let mut node_idx = 0;
    let mut ancestor_scale = 1.0;
    for ordinal in ordinals {
        let children = node_children(manifest, node_idx)?;
        let Some(child) = children.get(*ordinal) else {
            return Ok(None);
        };
        if let FlatCostNode::Scale { n, .. } = manifest.nodes[node_idx] {
            ancestor_scale *= f64::from(n);
        }
        node_idx = *child;
    }
    Ok(Some(make_match(
        section.section.clone(),
        manifest,
        node_idx,
        ordinals.to_vec(),
        ancestor_scale,
    )))
}

fn resolve_label(doc: &ManifestDoc, label: &ParsedLabel) -> Result<Vec<NodeMatch>> {
    let mut matches = Vec::new();
    for section in &doc.sections {
        if label
            .section
            .as_deref()
            .is_some_and(|expected| expected != section.section)
        {
            continue;
        }
        let mut section_matches = Vec::new();
        let mut path = Vec::new();
        walk_nodes(
            &section.manifest,
            0,
            &mut path,
            1.0,
            &mut |node_idx, path, ancestor_scale| {
                if section.manifest.node_labels[node_idx].as_deref() == Some(label.label.as_str()) {
                    section_matches.push(make_match(
                        section.section.clone(),
                        &section.manifest,
                        node_idx,
                        path,
                        ancestor_scale,
                    ));
                }
                Ok(())
            },
        )?;
        if section_matches.len() > 1 {
            bail!(
                "exact CostTree label {:?} occurs more than once in section {:?}",
                label.label,
                section.section
            );
        }
        matches.extend(section_matches);
    }
    Ok(matches)
}

fn walk_nodes<F: FnMut(usize, Vec<usize>, f64) -> Result<()>>(
    manifest: &Manifest,
    node_idx: usize,
    path: &mut Vec<usize>,
    ancestor_scale: f64,
    visit: &mut F,
) -> Result<()> {
    if node_idx >= manifest.nodes.len() {
        bail!("CostTree child index {node_idx} is outside the node array");
    }
    visit(node_idx, path.clone(), ancestor_scale)?;
    let children = node_children(manifest, node_idx)?;
    let child_scale = match manifest.nodes[node_idx] {
        FlatCostNode::Scale { n, .. } => ancestor_scale * f64::from(n),
        _ => ancestor_scale,
    };
    for (ordinal, child) in children.into_iter().enumerate() {
        path.push(ordinal);
        walk_nodes(manifest, child, path, child_scale, visit)?;
        path.pop();
    }
    Ok(())
}

fn validate_manifest(manifest: &Manifest) -> Result<()> {
    if manifest.nodes.is_empty() {
        bail!("CostTree has no root node");
    }
    if manifest.node_labels.len() != manifest.nodes.len() {
        bail!(
            "CostTree node_labels length {} does not match nodes length {}",
            manifest.node_labels.len(),
            manifest.nodes.len()
        );
    }
    for (node_idx, node) in manifest.nodes.iter().enumerate() {
        match node {
            FlatCostNode::Leaf(slot) if *slot >= manifest.slots.len() => {
                bail!("CostTree node {node_idx} references missing slot {slot}")
            }
            FlatCostNode::Scale { children, .. } if children.len() != 1 => {
                bail!("CostTree Scale node {node_idx} must have exactly one child")
            }
            FlatCostNode::Sum { children }
            | FlatCostNode::Max { children, .. }
            | FlatCostNode::Parallel { children, .. }
            | FlatCostNode::Scale { children, .. }
                if children.start > children.end || children.end > manifest.nodes.len() =>
            {
                bail!("CostTree node {node_idx} has an invalid child range {children:?}")
            }
            _ => {}
        }
        for child in node_children(manifest, node_idx)? {
            if child <= node_idx {
                bail!("CostTree node {node_idx} is not parent-before-child");
            }
        }
    }
    walk_nodes(manifest, 0, &mut Vec::new(), 1.0, &mut |_, _, _| Ok(()))
}

fn node_children(manifest: &Manifest, node_idx: usize) -> Result<Vec<usize>> {
    let range = match &manifest.nodes[node_idx] {
        FlatCostNode::Leaf(_) => return Ok(Vec::new()),
        FlatCostNode::Sum { children }
        | FlatCostNode::Max { children, .. }
        | FlatCostNode::Parallel { children, .. }
        | FlatCostNode::Scale { children, .. } => children.clone(),
    };
    if range.start > range.end || range.end > manifest.nodes.len() {
        bail!("CostTree node {node_idx} has invalid child range {range:?}");
    }
    Ok(range.collect())
}

fn make_match(
    section: String,
    manifest: &Manifest,
    node_idx: usize,
    path: Vec<usize>,
    ancestor_scale: f64,
) -> NodeMatch {
    NodeMatch {
        signature: NodeSignature {
            section: section.clone(),
            path: path.clone(),
            kind: node_kind(&manifest.nodes[node_idx]).to_owned(),
            label: manifest.node_labels[node_idx].clone(),
            leaves: descendant_leaves(manifest, node_idx),
        },
        section,
        node_idx,
        ancestor_scale,
    }
}

fn descendant_leaves(manifest: &Manifest, node_idx: usize) -> Vec<String> {
    let mut leaves = Vec::new();
    collect_descendant_leaves(manifest, node_idx, &mut leaves);
    leaves
}

fn collect_descendant_leaves(manifest: &Manifest, node_idx: usize, leaves: &mut Vec<String>) {
    match manifest.nodes.get(node_idx) {
        Some(FlatCostNode::Leaf(slot)) => {
            if let Some(leaf) = manifest.slots.get(*slot) {
                leaves.push(leaf.name.clone());
            }
        }
        Some(_) => {
            if let Ok(children) = node_children(manifest, node_idx) {
                for child in children {
                    collect_descendant_leaves(manifest, child, leaves);
                }
            }
        }
        None => {}
    }
}

fn node_kind(node: &FlatCostNode) -> &'static str {
    match node {
        FlatCostNode::Leaf(_) => "leaf",
        FlatCostNode::Sum { .. } => "sum",
        FlatCostNode::Max { .. } => "max",
        FlatCostNode::Parallel { .. } => "parallel",
        FlatCostNode::Scale { .. } => "scale",
    }
}

fn canonical_path(signature: &NodeSignature) -> String {
    if signature.path.is_empty() {
        format!("{}/root", signature.section)
    } else {
        format!(
            "{}/{}",
            signature.section,
            signature
                .path
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("/")
        )
    }
}

fn load_hardware_inputs(log_dir: &Path, selection: &Selection) -> HardwareInputs {
    let params = read_params(log_dir);
    let run_gpu_name =
        read_run_meta(log_dir).and_then(|(_, name)| (!name.trim().is_empty()).then_some(name));
    let workers = selection
        .occurrences
        .iter()
        .map(|occurrence| occurrence.worker.clone())
        .collect::<BTreeSet<_>>();
    let mut gpu_counts = resolve_worker_gpu_counts(log_dir, &workers)
        .unwrap_or_default()
        .into_iter()
        .map(|(pool, worker, count)| ((pool, worker), count.max(1) as f64))
        .collect::<HashMap<_, _>>();
    let mut defaulted_gpu_count = false;
    let root = repo_root().ok();
    let mut by_worker = HashMap::new();
    for occurrence in &selection.occurrences {
        let gpu_name = params
            .as_ref()
            .and_then(|document| document.pools.get(&occurrence.worker.0))
            .and_then(|pool| pool.groups.first())
            .and_then(|group| group.gpu.clone())
            .or_else(|| run_gpu_name.clone())
            .unwrap_or_default();
        let hardware = root.as_deref().and_then(|root| {
            if gpu_name.trim().is_empty() {
                None
            } else {
                load_gpu_spec(root, &gpu_name).map(|(canonical_name, spec)| HardwareRef {
                    requested_name: gpu_name.clone(),
                    canonical_name,
                    spec,
                })
            }
        });
        by_worker.insert(occurrence.worker.clone(), hardware);
        if !gpu_counts.contains_key(&occurrence.worker) {
            defaulted_gpu_count = true;
            gpu_counts.insert(occurrence.worker.clone(), 1.0);
        }
    }
    HardwareInputs {
        by_worker,
        gpu_counts,
        defaulted_gpu_count,
        params,
    }
}

fn read_params(log_dir: &Path) -> Option<ParamsDocument> {
    let path = crate::io::resolve_artifact_path(log_dir, "params.json");
    serde_json::from_slice(&fs::read(path).ok()?).ok()
}

fn hardware_gpu_names(inputs: &HardwareInputs) -> Vec<String> {
    let mut names = BTreeSet::new();
    for hardware in inputs.by_worker.values().flatten() {
        names.insert(format!(
            "{} ({})",
            hardware.requested_name, hardware.canonical_name
        ));
    }
    names.into_iter().collect()
}

async fn measure_scope(
    ctx: &SessionContext,
    selection: &Selection,
    manifests: &BTreeMap<WorkerKey, ManifestDoc>,
    hardware: &HardwareInputs,
    plans: &ScopeFoldPlans,
    lock_batch_size: bool,
) -> Result<MeasuredScope> {
    let predicates = selection
        .occurrences
        .iter()
        .map(|occurrence| {
            format!(
                "(CAST(pool_tag AS VARCHAR) = {} AND worker_id = {} AND CAST(section AS VARCHAR) = {})",
                sql_quote(&occurrence.worker.0),
                occurrence.worker.1,
                sql_quote(&occurrence.section)
            )
        })
        .collect::<Vec<_>>()
        .join(" OR ");
    let imbalance = fold::routing_imbalance_projection(ctx).await?;
    let sql = format!(
        "SELECT CAST(pool_tag AS VARCHAR) AS pool_tag, CAST(worker_id AS BIGINT) AS worker_id, CAST(section AS VARCHAR) AS section, slot_time_ms, slot_flops, slot_bytes{imbalance} FROM cost_log WHERE {predicates}"
    );
    let batches = collect(ctx, &sql).await?;
    let mut result = MeasuredScope::default();
    for occurrence in &selection.occurrences {
        let manifest = manifests
            .get(&occurrence.worker)
            .and_then(|doc| doc.section(&occurrence.section))
            .with_context(|| format!("selected worker {:?} disappeared", occurrence.worker))?;
        for slot in selected_leaf_slots(manifest, occurrence.node_idx) {
            let leaf = &manifest.slots[slot];
            if is_communication_kind(&leaf.kind) {
                result.communication_leaves.insert(leaf.name.clone());
            }
        }
    }
    for batch in batches {
        let pool_column = col(&batch, "pool_tag")?;
        let worker_column = col(&batch, "worker_id")?;
        let section_column = col(&batch, "section")?;
        let times_column = col(&batch, "slot_time_ms")?;
        let flops_column = col(&batch, "slot_flops")?;
        let bytes_column = col(&batch, "slot_bytes")?;
        let imbalance_column = batch.column_by_name(fold::ROUTING_IMBALANCE_COLUMN);
        for row in 0..batch.num_rows() {
            let pool = value_string(pool_column, row)?;
            let worker_value = value_f64(worker_column, row)?;
            if !worker_value.is_finite()
                || worker_value.fract() != 0.0
                || worker_value < 0.0
                || worker_value > f64::from(u16::MAX)
            {
                bail!("cost_log worker_id is not a u16 integer at row {row}");
            }
            let worker = worker_value as u16;
            let section = value_string(section_column, row)?;
            let key = (pool.clone(), worker, section.clone());
            let Some(&occurrence_index) = selection.occurrence_index.get(&key) else {
                continue;
            };
            let occurrence = &selection.occurrences[occurrence_index];
            let fold_plan = plans
                .by_section
                .get(&key)
                .with_context(|| format!("no fold plan for selected section {key:?}"))?;
            let scope_row = ScopeRow {
                slot_time_ms: value_f32_list(times_column, row)?,
                slot_flops: value_f32_list(flops_column, row)?,
                slot_bytes: value_f32_list(bytes_column, row)?,
                slot_routing_imbalance_ms: match imbalance_column {
                    Some(column) => value_f32_list(column, row)?,
                    None => Vec::new(),
                },
            };
            validate_row(&fold_plan.manifest, &scope_row)?;
            let gpu_count = hardware
                .gpu_counts
                .get(&occurrence.worker)
                .copied()
                .unwrap_or(1.0);
            let bandwidth_gbps = plans
                .bandwidth_gbps_by_worker
                .get(&occurrence.worker)
                .copied()
                .unwrap_or(0.0);
            let (row_rungs, row_routed_gpu_s) = fold_row_rungs(
                fold_plan,
                occurrence.node_idx,
                occurrence.ancestor_scale,
                &scope_row,
                gpu_count,
                bandwidth_gbps,
                lock_batch_size,
            );
            for (total, value) in result.rungs_gpu_s.iter_mut().zip(row_rungs) {
                *total += value;
            }
            result.routed_gpu_s += row_routed_gpu_s;
            result.rows += 1;
        }
    }
    if result.rows == 0 {
        bail!("CostTree selector matched manifests but no matching cost_log rows");
    }
    Ok(result)
}

/// One row's `[R0..R5]` (GPU-seconds) for the selected node: the whole-run
/// per-leaf substitution ([`fold::leaf_limits`]) folded from the selected
/// node with the whole-run balanced [`Attribution`]. R0 is the node's CostTree wall
/// fold; R1 equals it, since a subtree runs inside one iteration and holds no
/// scheduler idle. Also returns the routed-expert leaves' share of R5
/// ([`fold::RoutedWork`], GPU-seconds).
fn fold_row_rungs(
    fold_plan: &SectionFoldPlan,
    node_idx: usize,
    ancestor_scale: f64,
    row: &ScopeRow,
    gpu_count: f64,
    hardware_bandwidth_gbps: f64,
    lock_batch_size: bool,
) -> ([f64; LADDER_RUNGS], f64) {
    let manifest = &fold_plan.manifest;
    let slot_ns = row
        .slot_time_ms
        .iter()
        .map(|value| (value * 1e6).round() as i64)
        .collect::<Vec<_>>();
    let r0_ms = ancestor_scale * manifest.node_time_ns(node_idx, &slot_ns) as f64 / 1e6;
    let leaf_limits = (0..manifest.slots.len())
        .map(|slot| {
            fold::leaf_limits(
                fold_plan,
                slot,
                fold::balanced_time_ms(
                    row.slot_time_ms[slot],
                    row.slot_routing_imbalance_ms
                        .get(slot)
                        .copied()
                        .unwrap_or(0.0),
                ),
                row.slot_flops[slot],
                row.slot_bytes[slot],
                hardware_bandwidth_gbps,
                lock_batch_size,
            )
        })
        .collect::<Vec<_>>();
    let mut routed_ms = 0.0;
    let folded_ms = manifest.attribute(
        &mut Attribution::<FOLD_RUNGS>::default(),
        node_idx,
        RankFold::Balanced,
        TieBreak::Split,
        ancestor_scale,
        |slot| leaf_limits[slot].rungs(),
        |slot, contribution_ms| {
            if fold_plan.routed_experts_by_slot[slot] {
                routed_ms += fold::routed_work(
                    contribution_ms[FOLD_RUNGS - 1],
                    leaf_limits[slot].routed_share(),
                )
                .total();
            }
        },
    );
    let to_gpu_s = |ms: f64| ms * gpu_count / 1e3;
    let mut rungs = [to_gpu_s(r0_ms); LADDER_RUNGS];
    for (index, value) in folded_ms.into_iter().enumerate() {
        rungs[2 + index] = to_gpu_s(value);
    }
    (rungs, to_gpu_s(routed_ms))
}

/// Each selected worker's fold plan, built exactly as the whole-run ladder
/// builds it: grid peaks for unlocked R3 (`raw/kernel_grid_peaks.json`), the
/// GPU's sustained and achievable rates for R4a/R4b, and its spec for R5.
fn build_scope_fold_plans(
    log_dir: &Path,
    selection: &Selection,
    manifests: &BTreeMap<WorkerKey, ManifestDoc>,
    hardware: &HardwareInputs,
) -> ScopeFoldPlans {
    let grid_peak_catalog = grid_peaks::load_cached(log_dir);
    let root = repo_root().ok();
    let compute_dtypes = ComputeDtypeFields::for_repo(root.as_deref());
    let mut plans = ScopeFoldPlans {
        by_section: HashMap::new(),
        bandwidth_gbps_by_worker: HashMap::new(),
        grid_peaks_source: grid_peak_catalog.source.clone(),
        achievable_peaks_sources: BTreeSet::new(),
        caveats: Vec::new(),
        routed_experts_error: None,
    };
    let routed_expert_kinds = prepare::routed_expert_kinds(root.as_deref())
        .map_err(|error| plans.routed_experts_error = Some(format!("{error:#}")))
        .unwrap_or_default();
    let workers = selection
        .occurrences
        .iter()
        .map(|occurrence| occurrence.worker.clone())
        .collect::<BTreeSet<_>>();
    for worker in workers {
        let Some(manifest_doc) = manifests.get(&worker) else {
            continue;
        };
        let hardware_ref = hardware.by_worker.get(&worker).and_then(Option::as_ref);
        if hardware_ref.is_none() {
            let (pool_tag, worker_id) = &worker;
            plans.caveats.push(format!(
                "no gpu/spec.json entry for worker {pool_tag}/{worker_id}'s GPU; R3 defaults \
                 to its bandwidth basis and R5 hardware limit collapses onto R4b — add an alias"
            ));
        }
        let gpu_spec = hardware_ref.map(|value| value.spec).unwrap_or_default();
        let gpu_name = hardware_ref
            .map(|value| value.requested_name.clone())
            .unwrap_or_default();
        let achievable_peaks = achievable::load_cached(log_dir, &gpu_name);
        plans
            .achievable_peaks_sources
            .insert(achievable_peaks.source.clone());
        plans
            .caveats
            .extend(prepare::cross_node_communication_caveat([manifest_doc]));
        let single = BTreeMap::from([(worker.clone(), manifest_doc.clone())]);
        let (_, mut by_section) = prepare::build_section_fold_plans(
            &single,
            &grid_peak_catalog,
            &achievable_peaks,
            &gpu_spec,
            &compute_dtypes,
        );
        prepare::mark_routed_experts(by_section.values_mut(), &routed_expert_kinds);
        plans.by_section.extend(by_section);
        plans
            .bandwidth_gbps_by_worker
            .insert(worker, gpu_spec.mem_bandwidth_gbps);
    }
    plans
}

/// Rung names and definitions, in [`LADDER_RUNGS`] order.
fn ladder_definitions(lock_batch_size: bool) -> [(&'static str, String); LADDER_RUNGS] {
    [
        ("r0_measured", "selected CostTree node's wall fold (rank Max = slowest rank) times its worker GPU count"),
        ("r1_busy", "equal to R0: a CostTree subtree runs inside one iteration, so it holds no scheduler idle"),
        ("r2_balanced", "balanced fold of the observed leaf times (rank Max = mean, stream Parallel = max); R1 - R2 is rank imbalance inside the scope plus routed-expert imbalance a fused leaf logs (slot_routing_imbalance_ms)"),
        (
            "r3_per_config_best",
            if lock_batch_size {
                "equal to R2: the batch size is locked at each leaf's observed operating point"
            } else {
                "each leaf at its kernel config's best profiled grid throughput (raw/kernel_grid_peaks.json); R2 - R3 is batching"
            },
        ),
        ("r4a_sustained_limit", "each local leaf's work at the GPU's sustained back-to-back GEMM / copy rate; each communication leaf's bytes at its R4b link rate (no sustained link rate is measured); R3 - R4a is kernel gap"),
        ("r4b_achievable_limit", "each local leaf's work at the GPU's best measured GEMM / copy rate; each communication leaf's bytes at the best grid bus bandwidth among the configs of its kind in this run's manifests (raw/kernel_grid_peaks.json); R4a - R4b is power gap"),
        ("r5_hardware_limit", "each local leaf's work at the gpu/spec.json compute / HBM peak; each communication leaf's bytes at the one-way interconnect bandwidth (half the spec's bidirectional interconnect_bandwidth_gbps), a cross-node one (p2p_inter, NIC fabrics) at its R4b rate since the spec has no inter-node bandwidth; R4b - R5 is hardware gap"),
    ]
    .map(|(name, definition)| (name, definition.to_owned()))
}

/// Selected leaves whose kernel kind fuses communication into compute, as the
/// kind's DOC declares it (`KernelDoc.fuses_communication`). They stay local
/// kernels in every rung, bounded below by their network bytes at the link.
fn fused_communication_leaves(
    selection: &Selection,
    manifests: &BTreeMap<WorkerKey, ManifestDoc>,
) -> Value {
    let vocabulary = match repo_root().and_then(|root| crate::kernel_kinds::kernel_kinds(&root)) {
        Ok(vocabulary) => vocabulary,
        Err(error) => return json!({"status": "unavailable", "reason": format!("{error:#}")}),
    };
    let mut leaves = BTreeMap::new();
    for occurrence in &selection.occurrences {
        let Some(manifest) = manifests
            .get(&occurrence.worker)
            .and_then(|doc| doc.section(&occurrence.section))
        else {
            continue;
        };
        for slot in selected_leaf_slots(manifest, occurrence.node_idx) {
            let leaf = &manifest.slots[slot];
            if vocabulary["kinds"][&leaf.kind]["fuses_communication"] == json!(true) {
                leaves.insert(leaf.name.clone(), leaf.kind.clone());
            }
        }
    }
    json!({
        "status": "declared",
        "leaves": leaves,
        "definition": "selected leaves whose kernel kind moves data between GPUs inside a compute launch (KernelDoc.fuses_communication); every rung keeps them local: each limit is their FLOPs or HBM bytes at that rate, never below their network bytes at the one-way interconnect"
    })
}

fn sql_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "''"))
}

fn validate_row(manifest: &Manifest, row: &ScopeRow) -> Result<()> {
    let expected = manifest.slots.len();
    for (name, values) in [
        ("slot_time_ms", &row.slot_time_ms),
        ("slot_flops", &row.slot_flops),
        ("slot_bytes", &row.slot_bytes),
    ] {
        if values.len() != expected {
            bail!(
                "selected CostTree row has {name} length {}, expected manifest slot count {expected}",
                values.len()
            );
        }
        if values
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            bail!("selected CostTree row has invalid {name} values");
        }
    }
    let imbalance = &row.slot_routing_imbalance_ms;
    if !imbalance.is_empty() && imbalance.len() != expected {
        bail!(
            "selected CostTree row has slot_routing_imbalance_ms length {}, expected manifest slot count {expected}",
            imbalance.len()
        );
    }
    Ok(())
}

/// Slots of every leaf under `node_idx`, in tree order.
fn selected_leaf_slots(manifest: &Manifest, node_idx: usize) -> Vec<usize> {
    fn collect(manifest: &Manifest, node_idx: usize, slots: &mut Vec<usize>) {
        match &manifest.nodes[node_idx] {
            FlatCostNode::Leaf(slot) => slots.push(*slot),
            FlatCostNode::Sum { children }
            | FlatCostNode::Max { children, .. }
            | FlatCostNode::Parallel { children, .. }
            | FlatCostNode::Scale { children, .. } => {
                for child in children.clone() {
                    collect(manifest, child, slots);
                }
            }
        }
    }
    let mut slots = Vec::new();
    collect(manifest, node_idx, &mut slots);
    slots
}

async fn compute_semantic_floors(
    ctx: &SessionContext,
    log_dir: &Path,
    selection: &Selection,
    manifests: &BTreeMap<WorkerKey, ManifestDoc>,
    hardware: &HardwareInputs,
    lock_batch_size: bool,
) -> Result<SemanticFloors> {
    let params = hardware
        .params
        .as_ref()
        .context("raw/params.json is required to prove semantic model.work scope")?;
    let root = repo_root().context("repository root is required for location maps")?;
    let maps = load_location_maps(&root)?;
    let mut manifests = manifests.clone();
    let call_maps = call_locations::name_call_locations(Some(&root), log_dir, &mut manifests);
    // R6/R7 label the same workload the run-level ladder of this mode does:
    // unlocked rungs R3..R5 assume a saturated batch, so the replicated workload
    // (weight reads amortised); locked rungs keep each iteration, so the
    // occurrence-weighted iteration shapes.
    let labels = if lock_batch_size {
        floors::compute_batch_locked_run_labels(
            ctx,
            log_dir,
            FLOORS_TARGET_SAMPLED_ITERS,
            FLOORS_TARGET_SAMPLED_PREFILL_ITERS,
        )
        .await?
    } else {
        floors::compute_saturated_run_labels(ctx, log_dir, UNLOCKED_ITERATION_REPLICATION_FACTOR)
            .await?
    };
    // A pipeline stage's label is its own share of the model, mapped through its
    // part of the whole-pipeline map.
    let stages = pipeline::pipeline_stages(&manifests)?;

    let mut mapping_ids = BTreeSet::new();
    let mut semantic_names = BTreeSet::new();
    let mut common_hardware: Option<(String, String, String, GpuSpec)> = None;
    let mut total_compute_s = 0.0;
    let mut total_bytes = 0.0;
    let mut segmented_gpu_s = 0.0;

    for occurrence in &selection.occurrences {
        let pool_spec = pool_spec(params, &occurrence.worker.0).with_context(|| {
            format!(
                "params has no model spec for selected pool {:?}",
                occurrence.worker.0
            )
        })?;
        let hardware_ref = hardware
            .by_worker
            .get(&occurrence.worker)
            .and_then(|value| value.as_ref())
            .with_context(|| {
                format!(
                    "GPU spec unavailable for selected worker {:?}",
                    occurrence.worker
                )
            })?;
        let manifest_doc = &manifests[&occurrence.worker];
        let (pool_tag, worker_id) = &occurrence.worker;
        let map = match call_maps.get(pool_tag, *worker_id) {
            Some(call_map) => call_map?,
            None => select_location_map(
                &maps,
                &pool_spec.arch_type,
                manifest_doc,
                stages.contains_key(&occurrence.worker),
            )?,
        };
        mapping_ids.insert(map.mapping_id.clone());
        let hardware_key = (
            pool_spec.arch_type.clone(),
            pool_spec.dtype.clone(),
            hardware_ref.canonical_name.clone(),
        );
        if let Some((arch, dtype, gpu, _)) = &common_hardware {
            if arch != &hardware_key.0 || dtype != &hardware_key.1 || gpu != &hardware_key.2 {
                bail!("selected semantic scope spans heterogeneous model, dtype, or GPU specs");
            }
        } else {
            common_hardware = Some((
                hardware_key.0.clone(),
                hardware_key.1.clone(),
                hardware_key.2.clone(),
                hardware_ref.spec,
            ));
        }

        let selected = selected_semantics(map, manifest_doc, occurrence)?;
        let composition = labels.workers.get(&occurrence.worker).with_context(|| {
            let (pool_tag, worker_id) = &occurrence.worker;
            let labeler_error = labels
                .errors
                .get(&floors::saturated_worker_key(pool_tag, *worker_id))
                .or_else(|| labels.errors.get(&format!("{pool_tag}/{worker_id}")))
                .or_else(|| labels.errors.get(pool_tag))
                .map(|error| format!(": {error}"))
                .unwrap_or_default();
            format!(
                "model.work label missing for selected worker {:?}{labeler_error}",
                occurrence.worker
            )
        })?;
        let label = composition
            .labels
            .first()
            .context("model.work returned no worker label")?;
        let (occurrence_segmented_gpu_s, occurrence_compute_s, _) = semantic_floor_values(
            &label.label.segments,
            &selected,
            hardware_ref.spec,
            &pool_spec.dtype,
        )?;
        segmented_gpu_s += occurrence_segmented_gpu_s;
        total_compute_s += occurrence_compute_s;
        for semantic in selected {
            semantic_names.insert(semantic.clone());
            let matching = label
                .label
                .segments
                .iter()
                .filter(|segment| segment.name == semantic)
                .collect::<Vec<_>>();
            let segment = match matching.as_slice() {
                [segment] => *segment,
                [] => bail!("model.work label has no semantic segment {semantic:?}"),
                _ => bail!("model.work label has ambiguous semantic segment {semantic:?}"),
            };
            if !segment.flops.is_finite()
                || !segment.bytes.is_finite()
                || segment.flops < 0.0
                || segment.bytes < 0.0
            {
                bail!("model.work semantic segment {semantic:?} has invalid work");
            }
            total_bytes += segment.bytes;
        }
    }
    let (_, _, _, spec) = common_hardware.context("selected semantic scope has no workers")?;
    if spec.mem_bandwidth_gbps <= 0.0 {
        bail!("selected semantic scope has no positive fused hardware ceiling");
    }
    // One roofline over the scope: each row's FLOPs at its own dtype's peak,
    // all bytes at HBM bandwidth.
    let r7 = total_compute_s.max(total_bytes / (spec.mem_bandwidth_gbps * 1e9));
    Ok(SemanticFloors {
        r6_gpu_s: segmented_gpu_s,
        r7_gpu_s: r7,
        mapping_ids,
        semantic_names,
    })
}

fn pool_spec(params: &ParamsDocument, pool: &str) -> Option<PoolSpec> {
    let group = params.pools.get(pool)?.groups.first()?;
    Some(PoolSpec {
        arch_type: group.arch.arch_type.clone(),
        dtype: if group.arch.fp8 { "fp8" } else { "bf16" }.to_owned(),
    })
}

fn load_location_maps(root: &Path) -> Result<Vec<LocationMap>> {
    let directory = root.join("model/work/location_maps");
    let mut maps = Vec::new();
    for entry in fs::read_dir(&directory)
        .with_context(|| format!("read location-map directory {}", directory.display()))?
    {
        let path = entry?.path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
            continue;
        }
        let map: LocationMap = serde_json::from_slice(&fs::read(&path)?)
            .with_context(|| format!("parse location map {}", path.display()))?;
        if map.schema_version != 1 {
            bail!(
                "unsupported location-map schema {} in {}",
                map.schema_version,
                path.display()
            );
        }
        let mut names = BTreeSet::new();
        for location in &map.locations {
            if !names.insert(location.location.as_str()) {
                bail!(
                    "location map {:?} contains duplicate location",
                    map.mapping_id
                );
            }
        }
        maps.push(map);
    }
    Ok(maps)
}

/// The map whose locations are exactly the worker's; a pipeline stage's map need
/// only contain its locations (see `location.rs`).
fn select_location_map<'a>(
    maps: &'a [LocationMap],
    arch_type: &str,
    manifest_doc: &ManifestDoc,
    pipeline_stage: bool,
) -> Result<&'a LocationMap> {
    let expected = manifest_doc
        .sections
        .iter()
        .flat_map(|section| section.manifest.slots.iter())
        .filter(|leaf| !is_communication_kind(&leaf.kind))
        .map(|leaf| leaf.name.as_str())
        .collect::<BTreeSet<_>>();
    let candidates = maps
        .iter()
        .filter(|map| {
            map.arch_types
                .iter()
                .any(|candidate| candidate == arch_type)
        })
        .filter(|map| {
            let mapped = map
                .locations
                .iter()
                .map(|location| location.location.as_str())
                .collect::<BTreeSet<_>>();
            if pipeline_stage {
                mapped.is_superset(&expected)
            } else {
                mapped == expected
            }
        })
        .collect::<Vec<_>>();
    match candidates.as_slice() {
        [map] => Ok(map),
        [] => bail!(
            "no exact semantic location map for arch type {arch_type:?} and selected run manifest"
        ),
        _ => bail!(
            "multiple exact semantic location maps for arch type {arch_type:?}: {:?}",
            candidates
                .iter()
                .map(|map| map.mapping_id.as_str())
                .collect::<Vec<_>>()
        ),
    }
}

fn selected_semantics(
    map: &LocationMap,
    manifest_doc: &ManifestDoc,
    occurrence: &Occurrence,
) -> Result<BTreeSet<String>> {
    let rules = map
        .locations
        .iter()
        .map(|rule| (rule.location.as_str(), rule))
        .collect::<HashMap<_, _>>();
    let manifest = manifest_doc
        .section(&occurrence.section)
        .context("selected section missing while applying location map")?;
    // Location maps hold only non-communication leaves (model/work/README.md);
    // a communication leaf in the scope carries no semantic work. A location
    // is a leaf name, which may fill several slots (one router GEMM shared by
    // two layer kinds): like the whole-run ladder, it maps its semantics once.
    let leaf_names = selected_leaf_slots(manifest, occurrence.node_idx)
        .into_iter()
        .map(|slot| &manifest.slots[slot])
        .filter(|leaf| !is_communication_kind(&leaf.kind))
        .map(|leaf| leaf.name.clone())
        .collect::<BTreeSet<_>>();
    let mut semantics = BTreeSet::new();
    for location in leaf_names {
        let rule = rules
            .get(location.as_str())
            .with_context(|| format!("location map has no rule for selected leaf {location:?}"))?;
        for semantic in &rule.semantics {
            if !semantics.insert(semantic.clone()) {
                bail!("selected CostTree subtree maps semantic row {semantic:?} more than once");
            }
        }
    }
    Ok(semantics)
}

fn report_slug(selector: &Selector, signature: &NodeSignature) -> String {
    let source = match (&selector.raw_path, &selector.raw_label) {
        (Some(path), Some(label)) => format!("path={path}_label={label}"),
        (Some(path), None) => format!("path={path}"),
        (None, Some(label)) => format!("label={label}"),
        (None, None) => canonical_path(signature),
    };
    let mut slug = source
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect::<String>();
    while slug.contains("__") {
        slug = slug.replace("__", "_");
    }
    let digest = Sha256::digest(source.as_bytes());
    let suffix = format!(
        "_{}",
        digest[..6]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    let max_base = 80usize.saturating_sub(suffix.len());
    slug.truncate(max_base);
    format!("{}{}", slug.trim_matches('_'), suffix)
}

/// `(segmented R6, compute seconds, bytes)` of the selected semantics. Each row
/// runs at the peak of its own `compute_dtype` (an MXFP4 MoE's FP8 experts
/// beside its BF16 attention), like the whole-run ladder; `fallback_dtype`, the
/// pool's model dtype, only covers rows from labelers that predate it.
fn semantic_floor_values(
    segments: &[SemanticWork],
    selected: &BTreeSet<String>,
    spec: GpuSpec,
    fallback_dtype: &str,
) -> Result<(f64, f64, f64)> {
    if spec.mem_bandwidth_gbps <= 0.0 {
        bail!("semantic hardware spec has no positive bandwidth");
    }
    let mut compute_s = 0.0;
    let mut bytes = 0.0;
    let mut segmented = 0.0;
    for name in selected {
        let matches = segments
            .iter()
            .filter(|segment| &segment.name == name)
            .collect::<Vec<_>>();
        let segment = match matches.as_slice() {
            [segment] => *segment,
            [] => bail!("semantic segment {name:?} is missing"),
            _ => bail!("semantic segment {name:?} is ambiguous"),
        };
        let dtype = segment.compute_dtype.as_deref().unwrap_or(fallback_dtype);
        let peak = spec.peak_tflops(dtype);
        if peak <= 0.0 {
            bail!("semantic hardware spec has no positive {dtype} compute peak for {name:?}");
        }
        let segment_compute_s = segment.flops / (peak * 1e12);
        compute_s += segment_compute_s;
        bytes += segment.bytes;
        segmented += segment_compute_s.max(segment.bytes / (spec.mem_bandwidth_gbps * 1e9));
    }
    Ok((segmented, compute_s, bytes))
}

#[cfg(test)]
mod tests {
    use super::super::grid_peaks::GridPeakRates;
    use super::*;
    use cost_tree::LeafDesc;

    fn sample_manifest() -> Manifest {
        Manifest {
            slots: vec![
                LeafDesc {
                    name: "embedding".to_owned(),
                    kind: "elementwise".to_owned(),
                    kernel_config: json!({}),
                },
                LeafDesc {
                    name: "q_norm".to_owned(),
                    kind: "rms_norm".to_owned(),
                    kernel_config: json!({"dtype": "bf16"}),
                },
                LeafDesc {
                    name: "k_norm".to_owned(),
                    kind: "rms_norm".to_owned(),
                    kernel_config: json!({"dtype": "bf16"}),
                },
            ],
            nodes: vec![
                FlatCostNode::Sum { children: 1..3 },
                FlatCostNode::Leaf(0),
                FlatCostNode::Scale {
                    n: 2,
                    children: 3..4,
                },
                FlatCostNode::Sum { children: 4..6 },
                FlatCostNode::Leaf(1),
                FlatCostNode::Leaf(2),
            ],
            node_labels: vec![
                Some("root".to_owned()),
                Some("embedding".to_owned()),
                Some("layer".to_owned()),
                Some("qk".to_owned()),
                Some("q".to_owned()),
                Some("k".to_owned()),
            ],
            contention_rule: cost_tree::ContentionRule::CURRENT,
            slot_origins: Vec::new(),
        }
    }

    fn sample_doc() -> ManifestDoc {
        ManifestDoc {
            sections: vec![ManifestSection {
                section: "iter".to_owned(),
                manifest: sample_manifest(),
            }],
        }
    }

    fn test_spec() -> GpuSpec {
        let current = std::env::current_dir().unwrap();
        let root = current
            .ancestors()
            .find(|path| path.join("gpu/spec.json").is_file())
            .expect("find gpu/spec.json");
        load_gpu_spec(root, "H200").expect("H200 catalog entry").1
    }

    #[test]
    fn path_and_exact_label_select_the_same_node() {
        let manifests = BTreeMap::from([(("predict".to_owned(), 0), sample_doc())]);
        let path_selector = Selector::parse(Some("iter/1"), None).unwrap();
        let label_selector = Selector::parse(None, Some("layer")).unwrap();
        let path_selection = resolve_selection(&path_selector, &manifests).unwrap();
        let label_selection = resolve_selection(&label_selector, &manifests).unwrap();
        assert_eq!(path_selection.signature, label_selection.signature);
        assert_eq!(canonical_path(&path_selection.signature), "iter/1");
    }

    #[test]
    fn scale_selection_recurses_to_all_descendant_leaves() {
        let manifests = BTreeMap::from([(("predict".to_owned(), 0), sample_doc())]);
        let selector = Selector::parse(Some("iter/1"), None).unwrap();
        let selection = resolve_selection(&selector, &manifests).unwrap();
        let occurrence = &selection.occurrences[0];
        assert_eq!(selection.signature.leaves, ["q_norm", "k_norm"]);
        assert_eq!(occurrence.ancestor_scale, 1.0);
        let slots = selected_leaf_slots(&sample_manifest(), occurrence.node_idx);
        assert_eq!(slots, vec![1, 2]);
    }

    #[test]
    fn a_worker_without_a_gpu_spec_is_a_caveat() {
        let manifests = BTreeMap::from([(("predict".to_owned(), 0), sample_doc())]);
        let selector = Selector::parse(Some("iter/1"), None).unwrap();
        let selection = resolve_selection(&selector, &manifests).unwrap();
        let hardware = HardwareInputs {
            by_worker: HashMap::from([(("predict".to_owned(), 0), None)]),
            gpu_counts: HashMap::new(),
            defaulted_gpu_count: false,
            params: None,
        };
        let dir = tempfile::tempdir().unwrap();
        let plans = build_scope_fold_plans(dir.path(), &selection, &manifests, &hardware);
        assert_eq!(plans.caveats.len(), 1);
        assert!(plans.caveats[0].contains("no gpu/spec.json entry for worker predict/0"));
    }

    /// The whole-run fold plan of `manifest` on the test GPU with the given grid
    /// peaks; the tests fold it batch locked, so R3 = R2.
    fn plan_with(
        manifest: Manifest,
        grid_peaks: &[(&str, Value, GridPeakRates)],
    ) -> SectionFoldPlan {
        let doc = ManifestDoc {
            sections: vec![ManifestSection {
                section: "iter".to_owned(),
                manifest,
            }],
        };
        let (_, mut plans) = prepare::build_section_fold_plans(
            &BTreeMap::from([(("predict".to_owned(), 0), doc)]),
            &grid_peaks::GridPeakCatalog::for_test(grid_peaks),
            &achievable::AchievablePeaks::for_test(&[], 0.0),
            &test_spec(),
            &ComputeDtypeFields::default(),
        );
        plans
            .remove(&("predict".to_owned(), 0, "iter".to_owned()))
            .expect("iter plan")
    }

    fn sample_row() -> ScopeRow {
        // q_norm and k_norm move 1 ms and 2 ms of bytes at H200's HBM peak.
        ScopeRow {
            slot_time_ms: vec![1.0, 2.0, 3.0],
            slot_flops: vec![0.0, 0.0, 0.0],
            slot_bytes: vec![0.0, 4.8e9, 9.6e9],
            slot_routing_imbalance_ms: Vec::new(),
        }
    }

    /// `sample_row` with slot 2 as a collective: 0.9 GB per GPU on the wire,
    /// 2 ms at H200's 450 GB/s one-way NVLink, 2.5 ms at a 360 GB/s bus peak.
    fn network_row() -> ScopeRow {
        let mut row = sample_row();
        row.slot_bytes[2] = 0.9e9;
        row
    }

    fn all_reduce_peak(kind: &str) -> (&str, Value, GridPeakRates) {
        let rates = GridPeakRates {
            gbps: 360.0,
            ..GridPeakRates::default()
        };
        (kind, json!({"tp": 8}), rates)
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-12, "{actual} != {expected}");
    }

    #[test]
    fn scoped_ladder_folds_the_selected_scale_node() {
        let plan = plan_with(sample_manifest(), &[]);
        let bandwidth = test_spec().mem_bandwidth_gbps;
        // `layer` = Scale 2 over Sum(q_norm, k_norm), on 2 GPUs.
        let rungs = fold_row_rungs(&plan, 2, 1.0, &sample_row(), 2.0, bandwidth, true).0;
        assert_close(rungs[0], 0.020);
        assert_close(rungs[1], rungs[0]);
        assert_close(rungs[2], 0.020);
        assert_close(rungs[3], rungs[2]);
        assert_close(rungs[6], 0.012);
        assert!(rungs.windows(2).all(|pair| pair[0] >= pair[1] - 1e-12));
    }

    /// A leaf's routing imbalance stays in R0 = R1 (the wall fold of logged
    /// times) and leaves R2 onward, so it reads as part of R1 - R2.
    #[test]
    fn scoped_balanced_rung_drops_routing_imbalance() {
        let plan = plan_with(sample_manifest(), &[]);
        let bandwidth = test_spec().mem_bandwidth_gbps;
        let mut row = sample_row();
        row.slot_routing_imbalance_ms = vec![0.0, 0.0, 1.0];
        let rungs = fold_row_rungs(&plan, 2, 1.0, &row, 2.0, bandwidth, true).0;
        assert_close(rungs[0], 0.020);
        assert_close(rungs[1], 0.020);
        assert_close(rungs[2], 0.016);
        assert!(rungs.windows(2).all(|pair| pair[0] >= pair[1] - 1e-12));
    }

    #[test]
    fn scoped_communication_is_limited_by_link_rates() {
        let mut manifest = sample_manifest();
        manifest.slots[2].kind = "all_reduce".to_owned();
        let plan = plan_with(manifest, &[all_reduce_peak("all_reduce")]);
        let bandwidth = test_spec().mem_bandwidth_gbps;
        // The all-reduce alone (Scale 2 above it, 2 GPUs): R2 = R3 = 3 ms,
        // R4a = R4b = 2.5 ms at the kind's bus peak, R5 = 2 ms at the link.
        let alone = fold_row_rungs(&plan, 5, 2.0, &network_row(), 2.0, bandwidth, true).0;
        assert_close(alone[3], 0.012);
        assert_close(alone[4], 0.010);
        assert_close(alone[5], 0.010);
        assert_close(alone[6], 0.008);
        // In the layer, R5 adds q_norm's 1 ms of HBM bytes to the link's 2 ms.
        let rungs = fold_row_rungs(&plan, 2, 1.0, &network_row(), 2.0, bandwidth, true).0;
        assert_close(rungs[6], 0.012);
        assert!(rungs.windows(2).all(|pair| pair[0] >= pair[1] - 1e-12));
    }

    #[test]
    fn a_fused_leaf_is_local_work_bounded_below_by_its_network_bytes() {
        // 1 TFLOP of bf16 GEMM (~1 ms at H200's peak) fused with a gather.
        let fused = |network_bytes_per_flop: f64| {
            let mut manifest = sample_manifest();
            manifest.slots[2].kind = "fused_ag_gemm".to_owned();
            manifest.slots[2].kernel_config = json!({"dtype": "bf16"});
            let rates = GridPeakRates {
                network_bytes_per_flop,
                ..GridPeakRates::default()
            };
            let plan = plan_with(
                manifest,
                &[("fused_ag_gemm", json!({"dtype": "bf16"}), rates)],
            );
            let bandwidth = test_spec().mem_bandwidth_gbps;
            fold::leaf_limits(&plan, 2, 10.0, 1e12, 1e9, bandwidth, true)
        };
        let spec = test_spec();
        let compute_ms = 1e12 / spec.peak_tflops("bf16") / 1e9;
        // 0.9 GB on the wire is 2 ms at the 450 GB/s one-way link: it binds.
        let network_bound = fused(0.9e-3);
        assert_close(network_bound.network_bytes, 0.9e9);
        assert_close(network_bound.local_bytes, 1e9);
        assert_close(network_bound.hardware_ms, 2.0);
        assert_eq!(network_bound.bound, fold::LeafBound::Network);
        // 9 MB is 0.02 ms: the local compute limit stands.
        let compute_bound = fused(0.9e-5);
        assert_close(compute_bound.hardware_ms, compute_ms);
        assert_eq!(compute_bound.bound, fold::LeafBound::Compute);
        // Without a ratio (any other local kind) there is no network floor.
        assert_close(fused(0.0).network_bytes, 0.0);
        // A routed-expert call keeps only its local work as necessary: the
        // network floor of a fused dispatch/combine stays communication.
        assert_close(network_bound.routed_share().0, compute_ms / 2.0);
        assert!(network_bound.routed_share().1);
        assert_close(compute_bound.routed_share().0, 1.0);
    }

    #[test]
    fn a_routed_expert_leaf_keeps_its_r5_as_necessary_work() {
        let mut manifest = sample_manifest();
        manifest.slots[2].kind = "nvfp4_fused_moe".to_owned();
        let mut plan = plan_with(manifest, &[]);
        let bandwidth = test_spec().mem_bandwidth_gbps;
        let (_, unmarked) = fold_row_rungs(&plan, 2, 1.0, &sample_row(), 2.0, bandwidth, true);
        assert_close(unmarked, 0.0);
        prepare::mark_routed_experts([&mut plan], &BTreeSet::from(["nvfp4_fused_moe".to_owned()]));
        // `layer` = Scale 2 over Sum(q_norm, k_norm): k_norm's 2 ms at HBM peak,
        // twice, on 2 GPUs; q_norm is not routed.
        let (rungs, routed) = fold_row_rungs(&plan, 2, 1.0, &sample_row(), 2.0, bandwidth, true);
        assert_close(routed, 0.008);
        assert!(routed <= rungs[6]);
    }

    #[test]
    fn scoped_uses_the_whole_run_communication_classifier() {
        // `all_reduce_fusion` was missing from scoped's former private list,
        // which charged its bus bytes to HBM as local work.
        let mut manifest = sample_manifest();
        manifest.slots[2].kind = "all_reduce_fusion".to_owned();
        let plan = plan_with(manifest, &[all_reduce_peak("all_reduce_fusion")]);
        let bandwidth = test_spec().mem_bandwidth_gbps;
        let alone = fold_row_rungs(&plan, 5, 2.0, &network_row(), 2.0, bandwidth, true).0;
        assert_close(alone[5], 0.010);
        assert_close(alone[6], 0.008);
    }

    #[test]
    fn communication_without_a_measured_bus_peak_keeps_its_time_until_r5() {
        let mut manifest = sample_manifest();
        manifest.slots[2].kind = "all_reduce".to_owned();
        let plan = plan_with(manifest, &[]);
        let bandwidth = test_spec().mem_bandwidth_gbps;
        let alone = fold_row_rungs(&plan, 5, 2.0, &network_row(), 2.0, bandwidth, true).0;
        assert_close(alone[5], 0.012);
        assert_close(alone[6], 0.008);
    }

    #[test]
    fn semantic_floors_reconcile_or_report_missing_work_explicitly() {
        let segments = vec![SemanticWork {
            name: "q_norm".to_owned(),
            flops: 1e9,
            bytes: 2e9,
            necessary_gpu_s: 0.0,
            compute_dtype: Some("bf16".to_owned()),
        }];
        let selected = BTreeSet::from(["q_norm".to_owned()]);
        let spec = test_spec();
        let (segmented, compute_s, bytes) =
            semantic_floor_values(&segments, &selected, spec, "bf16").unwrap();
        let fused = compute_s.max(bytes / (spec.mem_bandwidth_gbps * 1e9));
        assert!(segmented >= fused);
        let missing = BTreeSet::from(["k_norm".to_owned()]);
        let error = semantic_floor_values(&segments, &missing, spec, "bf16").unwrap_err();
        assert!(error.to_string().contains("missing"));
    }

    #[test]
    fn each_semantic_row_runs_at_its_own_dtype_peak() {
        // Catches an FP8 MoE row timed at the pool's BF16 peak, which put a
        // scope's R6 above its R5.
        let spec = test_spec();
        let row = |dtype: Option<&str>| SemanticWork {
            name: "experts".to_owned(),
            flops: 1e12,
            bytes: 0.0,
            necessary_gpu_s: 0.0,
            compute_dtype: dtype.map(str::to_owned),
        };
        let selected = BTreeSet::from(["experts".to_owned()]);
        let (fp8, _, _) =
            semantic_floor_values(&[row(Some("fp8"))], &selected, spec, "bf16").unwrap();
        let (fallback, _, _) =
            semantic_floor_values(&[row(None)], &selected, spec, "bf16").unwrap();
        assert_close(fp8, 1.0 / spec.peak_tflops("fp8"));
        assert_close(fallback, 1.0 / spec.peak_tflops("bf16"));
        assert!(fp8 < fallback);
    }

    #[test]
    fn ambiguous_label_is_rejected() {
        let mut doc = sample_doc();
        doc.sections[0].manifest.node_labels[1] = Some("duplicate".to_owned());
        doc.sections[0].manifest.node_labels[4] = Some("duplicate".to_owned());
        let manifests = BTreeMap::from([(("predict".to_owned(), 0), doc)]);
        let selector = Selector::parse(None, Some("duplicate")).unwrap();
        let error = resolve_selection(&selector, &manifests).unwrap_err();
        assert!(format!("{error:#}").contains("more than once"));
    }

    #[test]
    fn path_parser_accepts_section_root_and_rejects_empty_components() {
        let parsed = parse_path("iter/root/1").unwrap();
        assert_eq!(parsed.section.as_deref(), Some("iter"));
        assert_eq!(parsed.ordinals, vec![1]);
        assert!(parse_path("iter//1").is_err());
        assert!(parse_path("iter/nope").is_err());
    }
}
