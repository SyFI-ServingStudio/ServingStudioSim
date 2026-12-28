//! Labeler-derived necessary-work floors — two independent lower bounds that sit
//! BELOW the R5 `hardware_limit` green. R5 is a roofline of the sim's *actual*
//! per-kernel work (weights re-loaded every iteration, activation I/O, sim's attention
//! approximation), so it is not the true floor. Here we aggregate each level's
//! workload (reusing the `workload-conservation` subject's `groups` parser — never
//! the cost tree's `slot_flops`/`slot_bytes`, to stay independent) and hand it to the
//! Python `model.work` labeler, which returns two roofline floors per level in GPU·s:
//!
//! - **scope-fused** — global roofline `max(ΣFLOPs/peak, Σbytes/bw)` of the run's
//!   whole token workload as one fused mega-forward (weights counted once): the
//!   loosest, truly irreducible floor. The stable labeler wire field remains
//!   `necessary` for schema compatibility.
//! - **segmented** — `Σ_seg max(compute, memory)`: per-op serial bound (≥ necessary).
//!
//! Unlocked run-level waterfalls use one mega-batch per level and one 10,000×
//! saturated row per worker. Batch-locked run-level waterfalls instead deduplicate
//! exact iteration shapes and add occurrence-weighted per-iteration rooflines, so
//! work never crosses a fixed-batch boundary. Exact iteration detail uses the
//! observed workload directly in locked mode; unlocked mode replicates its
//! independent batch entries before labeling and normalizes the result back to one
//! iteration. Replication amortizes weights without changing sequence geometry.
//! The labeler is a subprocess
//! (`uv run python -m model.work.floors`). Transport/parse failure degrades the
//! request; a per-level label failure degrades only that scope and leaves other
//! worker/pool labels available.
//!
//! A pipeline-parallel stage owns only its layers ([`super::pipeline`]). Every
//! request names the run's stages and their layer ranges, and the labeler gives a
//! stage level its share of the whole model's label, so the stages of one pipeline
//! add up to one whole-model floor. A pipelined pool's floor, and the cluster over
//! it, are those sums; they are never labelled as one pooled workload, which would
//! push each microbatch through the whole model once per stage. Identical locked
//! compositions (every stage of one pipeline) are sent once.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{anyhow, Context, Result};
use datafusion::prelude::SessionContext;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::conservation::workload::{
    collect_iteration_workload, collect_workload_by_worker, collect_workload_shapes_by_worker,
    WeightedWorkload, WorkloadTotals,
};
use crate::kernel_query::owning_repo_root;

use super::pipeline::{read_pipeline_stages, PipelineStages};

/// One level's two labeler floors, in GPU·seconds. Ordered `fused ≤ segmented`.
#[derive(Clone, Copy, Default)]
pub(super) struct Floors {
    pub(super) fused: f64,
    pub(super) segmented: f64,
}

impl Floors {
    /// Add routed-expert calls' own work (GPU·s), which the labeler leaves to
    /// the run: necessary as is, so it adds to both floors unchanged.
    pub(super) fn add_routed(&mut self, routed_gpu_s: f64) {
        self.fused += routed_gpu_s;
        self.segmented += routed_gpu_s;
    }

    fn add_scaled(&mut self, other: Self, scale: f64) {
        self.fused += other.fused * scale;
        self.segmented += other.segmented * scale;
    }
}

#[derive(Clone, Debug)]
pub(super) struct SemanticWork {
    pub(super) name: String,
    pub(super) flops: f64,
    pub(super) bytes: f64,
    pub(super) necessary_gpu_s: f64,
    /// Precision this row's math runs at. The labeler decides it per row because a
    /// checkpoint is mixed — an FP8 MoE still keeps its router and its BF16
    /// FlashMLA kernel off the FP8 tensor cores. None when the run's owning
    /// checkout ships a labeler that predates per-row dtype; consumers fall
    /// back to that pool's model dtype, which was the implicit rule then.
    pub(super) compute_dtype: Option<String>,
}

pub(super) struct IterationLabel {
    pub(super) floors: Floors,
    pub(super) segments: Vec<SemanticWork>,
}

pub(super) struct WeightedIterationLabel {
    pub(super) label: IterationLabel,
    pub(super) occurrences: u64,
}

pub(super) struct WorkerComposition {
    pub(super) labels: Vec<WeightedIterationLabel>,
    pub(super) floors: Floors,
}

#[derive(Clone, Copy, Debug, Default)]
struct CompositionStats {
    unique_shapes: u64,
    iterations: u64,
    affine_bases: u64,
    direct_fallback_bases: u64,
}

impl IterationLabel {
    fn normalize(&mut self, normalization: f64) {
        self.floors.fused /= normalization;
        self.floors.segmented /= normalization;
        for segment in &mut self.segments {
            segment.flops /= normalization;
            segment.bytes /= normalization;
            segment.necessary_gpu_s /= normalization;
        }
    }
}

pub(super) struct RunLabels {
    pub(super) floors: FloorsByLevel,
    pub(super) workers: HashMap<(String, u16), WorkerComposition>,
    /// By level key, in order: the report lists one caveat per error.
    pub(super) errors: BTreeMap<String, String>,
    /// Distinct shapes in the *sample* that was labeled.
    pub(super) batch_locked_unique_shapes: Option<usize>,
    /// Iterations the floors describe: the exact run total the sample is anchored to.
    pub(super) batch_locked_iterations: Option<u64>,
    /// Iterations actually labeled, before anchoring.
    pub(super) batch_locked_sampled_iterations: Option<u64>,
    pub(super) batch_locked_sample_stride: Option<u64>,
    pub(super) batch_locked_prefill_iterations: Option<u64>,
    pub(super) batch_locked_sampled_prefill_iterations: Option<u64>,
    pub(super) batch_locked_affine_bases: Option<u64>,
    pub(super) batch_locked_direct_fallback_bases: Option<u64>,
}

struct ParsedLabels {
    labels: HashMap<String, IterationLabel>,
    errors: BTreeMap<String, String>,
    composition_stats: HashMap<String, CompositionStats>,
}

/// One layer stack of a pool's model: the semantic rows named `<tag>.…` cover it.
#[derive(Clone, Debug, Deserialize)]
pub(super) struct LayerStack {
    pub(super) tag: String,
    /// Not decoder layers: a speculative proposer's.
    pub(super) staged: bool,
    /// Its layers, when the model definition names them; an MTP pass counts as one past
    /// the decoder's. Empty for a stack this deployment never runs.
    pub(super) layers: Option<Vec<u32>>,
}

/// Each pool's layer stacks, or why its model has none.
pub(super) fn layer_stacks(
    log_dir: &Path,
    pools: &[&str],
) -> Result<BTreeMap<String, Result<Vec<LayerStack>, String>>> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Pool {
        Error { error: String },
        Stacks { stacks: Vec<LayerStack> },
    }
    #[derive(Deserialize)]
    struct Response {
        pools: BTreeMap<String, Pool>,
    }
    let response = run_labeler_request(log_dir, &json!({ "layer_stacks": pools }))?;
    let response: Response =
        serde_json::from_value(response).context("parse the labeler's layer stacks")?;
    Ok(response
        .pools
        .into_iter()
        .map(|(pool_tag, pool)| match pool {
            Pool::Stacks { stacks } => (pool_tag, Ok(stacks)),
            Pool::Error { error } => (pool_tag, Err(error)),
        })
        .collect())
}

/// Per-level floors keyed exactly like `levels.rs`'s level `key`:
/// `"cluster"` | `<pool_tag>` | `"<pool_tag>/<worker_id>"`.
pub(super) type FloorsByLevel = HashMap<String, Floors>;

/// Aggregate the run's workload per level, hand it to the labeler, and return the two
/// floors per level. Transport errors propagate so the caller can degrade the whole
/// label stage; individual level errors stay in `RunLabels::errors`, preserving every
/// independently valid scope.
pub(super) async fn compute_saturated_run_labels(
    ctx: &SessionContext,
    log_dir: &Path,
    replication_factor: u32,
) -> Result<RunLabels> {
    if replication_factor == 0 {
        return Err(anyhow!("worker replication factor must be positive"));
    }
    let mut by_worker = collect_workload_by_worker(ctx).await?;
    // A sampled cost log's work totals cover 1 in N iterations.
    let coverage_weight = crate::io::read_cost_log_coverage(log_dir).weight();
    for totals in by_worker.values_mut() {
        totals.scale(coverage_weight);
    }
    if by_worker.is_empty() {
        return Err(anyhow!("no cost_log workload rows to aggregate"));
    }
    let stages = read_pipeline_stages(log_dir)?;
    let mut levels = rollup_levels(&by_worker, &stages);
    let normalization = f64::from(replication_factor);
    for ((pool_tag, worker_id), totals) in &by_worker {
        let mut saturated_totals = totals.clone();
        saturated_totals.scale(normalization);
        levels.insert(saturated_worker_key(pool_tag, *worker_id), saturated_totals);
    }
    let response = run_labeler_json(log_dir, &levels, &stages)?;
    let ParsedLabels {
        mut labels,
        mut errors,
        ..
    } = parse_labels(&response)?;
    let mut workers = HashMap::new();
    for (pool_tag, worker_id) in by_worker.keys() {
        let key = saturated_worker_key(pool_tag, *worker_id);
        if let Some(mut label) = labels.remove(&key) {
            label.normalize(normalization);
            workers.insert(
                (pool_tag.clone(), *worker_id),
                WorkerComposition {
                    floors: label.floors,
                    labels: vec![WeightedIterationLabel {
                        label,
                        occurrences: 1,
                    }],
                },
            );
        }
    }
    let mut floors: FloorsByLevel = labels
        .into_iter()
        .map(|(key, label)| (key, label.floors))
        .collect();
    add_pipelined_rollups(&by_worker, &stages, &mut floors, &mut errors);
    Ok(RunLabels {
        floors,
        workers,
        errors,
        batch_locked_unique_shapes: None,
        batch_locked_iterations: None,
        batch_locked_sampled_iterations: None,
        batch_locked_sample_stride: None,
        batch_locked_prefill_iterations: None,
        batch_locked_sampled_prefill_iterations: None,
        batch_locked_affine_bases: None,
        batch_locked_direct_fallback_bases: None,
    })
}

/// Label every distinct sampled iteration shape once and compose the results while
/// preserving iteration boundaries. Equal shapes are weighted by occurrence count;
/// no weights are amortized across separate batches. Worker floors then add into
/// pool/cluster floors only when that whole scope is available.
///
/// The shapes come stratified — a hashed sample of the prefill-carrying iterations
/// and a strided slice of the decode-only ones, each reweighted so the weights
/// already sum to the worker's exact iteration count. See
/// [`collect_workload_shapes_by_worker`] for why a flat sample is the wrong shape of
/// approximation here.
pub(super) async fn compute_batch_locked_run_labels(
    ctx: &SessionContext,
    log_dir: &Path,
    target_sampled_decode_iterations: u64,
    target_sampled_prefill_iterations: u64,
) -> Result<RunLabels> {
    let samples_by_worker = collect_workload_shapes_by_worker(
        ctx,
        crate::io::read_cost_log_coverage(log_dir).every(),
        target_sampled_decode_iterations,
        target_sampled_prefill_iterations,
    )
    .await?;
    let shapes_by_worker: HashMap<(String, u16), Vec<WeightedWorkload>> = samples_by_worker
        .iter()
        .map(|(worker_key, sample)| (worker_key.clone(), sample.shapes.clone()))
        .collect();
    if shapes_by_worker.is_empty() {
        return Err(anyhow!("no cost_log iteration workloads to label"));
    }

    let mut worker_keys: Vec<(String, u16)> = shapes_by_worker.keys().cloned().collect();
    worker_keys.sort();
    let batch_locked_unique_shapes = shapes_by_worker.values().map(Vec::len).sum();
    let batch_locked_iterations = samples_by_worker
        .values()
        .map(|sample| sample.iterations)
        .sum();
    let batch_locked_labeled_iterations = samples_by_worker
        .values()
        .map(|sample| sample.labeled_iterations)
        .sum();
    let batch_locked_prefill_iterations = samples_by_worker
        .values()
        .map(|sample| sample.prefill_iterations)
        .sum();
    let batch_locked_sampled_prefill_iterations = samples_by_worker
        .values()
        .map(|sample| sample.sampled_prefill_iterations)
        .sum();
    let batch_locked_decode_stride = samples_by_worker
        .values()
        .map(|sample| sample.decode_stride)
        .max()
        .unwrap_or(1);
    let stages = read_pipeline_stages(log_dir)?;
    let request = build_locked_request(&shapes_by_worker, &stages);
    let response = run_labeler_request(log_dir, &request)?;
    let ParsedLabels {
        mut labels,
        errors,
        mut composition_stats,
    } = parse_labels(&response)?;

    let mut workers = HashMap::new();
    let mut returned_stats = CompositionStats::default();
    for worker_key in &worker_keys {
        let worker_level_key = format!("{}/{}", worker_key.0, worker_key.1);
        if errors.contains_key(&worker_level_key) {
            continue;
        }
        let Some(label) = labels.remove(&worker_level_key) else {
            continue;
        };
        let stats = composition_stats
            .remove(&worker_level_key)
            .with_context(|| {
                format!("locked label {worker_level_key:?} missing composition stats")
            })?;
        let expected_shapes = &shapes_by_worker[worker_key];
        let expected_iterations: u64 = expected_shapes.iter().map(|shape| shape.occurrences).sum();
        if stats.unique_shapes != expected_shapes.len() as u64
            || stats.iterations != expected_iterations
        {
            return Err(anyhow!(
                "locked labeler composition mismatch for {worker_level_key:?}: Rust observed {} unique shapes / {expected_iterations} iterations, labeler returned {} / {}",
                expected_shapes.len(),
                stats.unique_shapes,
                stats.iterations,
            ));
        }
        returned_stats.unique_shapes += stats.unique_shapes;
        returned_stats.iterations += stats.iterations;
        returned_stats.affine_bases += stats.affine_bases;
        returned_stats.direct_fallback_bases += stats.direct_fallback_bases;

        workers.insert(
            worker_key.clone(),
            WorkerComposition {
                floors: label.floors,
                labels: vec![WeightedIterationLabel {
                    label,
                    occurrences: 1,
                }],
            },
        );
    }
    let floors = rollup_locked_floors(&worker_keys, &workers);
    Ok(RunLabels {
        floors,
        workers,
        errors,
        batch_locked_unique_shapes: Some(batch_locked_unique_shapes),
        batch_locked_iterations: Some(batch_locked_iterations),
        batch_locked_sampled_iterations: Some(batch_locked_labeled_iterations),
        batch_locked_sample_stride: Some(batch_locked_decode_stride),
        batch_locked_prefill_iterations: Some(batch_locked_prefill_iterations),
        batch_locked_sampled_prefill_iterations: Some(batch_locked_sampled_prefill_iterations),
        batch_locked_affine_bases: Some(returned_stats.affine_bases),
        batch_locked_direct_fallback_bases: Some(returned_stats.direct_fallback_bases),
    })
}

/// Label one worker iteration after replicating its independent batch entries.
/// `replication_factor=1` is the exact locked batch. A larger factor is the unlocked
/// large-batch counterfactual: additive compute/KV work scales, while model weights
/// remain loaded once inside `model.work`; all output is normalized back to one
/// original iteration before returning.
pub(super) async fn compute_iteration_label(
    ctx: &SessionContext,
    log_dir: &Path,
    pool_tag: &str,
    worker_id: u16,
    iter_id: u64,
    replication_factor: u32,
) -> Result<IterationLabel> {
    if replication_factor == 0 {
        return Err(anyhow!("iteration replication factor must be positive"));
    }
    let mut totals = collect_iteration_workload(ctx, pool_tag, worker_id, iter_id).await?;
    if totals.matmul_tokens <= 0.0 {
        return Err(anyhow!("iteration has no model workload to label"));
    }
    let normalization = f64::from(replication_factor);
    totals.scale(normalization);
    let level_key = format!("{pool_tag}/{worker_id}");
    let levels = HashMap::from([(level_key.clone(), totals)]);
    let response = run_labeler_json(log_dir, &levels, &read_pipeline_stages(log_dir)?)?;
    let mut parsed = parse_labels(&response)?;
    if let Some(error) = parsed.errors.remove(&level_key) {
        return Err(anyhow!("labeler could not label iteration: {error}"));
    }
    let mut label = parsed
        .labels
        .remove(&level_key)
        .context("labeler output missing iteration")?;
    label.normalize(normalization);
    Ok(label)
}

pub(super) fn saturated_worker_key(pool_tag: &str, worker_id: u16) -> String {
    // `model.work.floors` resolves the model spec from the first slash-delimited
    // component, so this private key remains batchable with ordinary level keys.
    format!("{pool_tag}/__saturated_worker__/{worker_id}")
}

fn rollup_locked_floors(
    expected_workers: &[(String, u16)],
    workers: &HashMap<(String, u16), WorkerComposition>,
) -> FloorsByLevel {
    let mut floors = HashMap::new();
    let mut expected_by_pool: HashMap<&str, usize> = HashMap::new();
    let mut available_by_pool: HashMap<&str, (usize, Floors)> = HashMap::new();
    for (pool_tag, worker_id) in expected_workers {
        *expected_by_pool.entry(pool_tag.as_str()).or_default() += 1;
        if let Some(composition) = workers.get(&(pool_tag.clone(), *worker_id)) {
            floors.insert(format!("{pool_tag}/{worker_id}"), composition.floors);
            let (count, pool_floors) = available_by_pool.entry(pool_tag).or_default();
            *count += 1;
            pool_floors.add_scaled(composition.floors, 1.0);
        }
    }
    let mut cluster_floors = Floors::default();
    let mut complete_cluster = true;
    for (pool_tag, expected_count) in expected_by_pool {
        match available_by_pool.get(pool_tag) {
            Some((available_count, pool_floors)) if *available_count == expected_count => {
                floors.insert(pool_tag.to_string(), *pool_floors);
                cluster_floors.add_scaled(*pool_floors, 1.0);
            }
            _ => complete_cluster = false,
        }
    }
    if complete_cluster && workers.len() == expected_workers.len() {
        floors.insert("cluster".to_string(), cluster_floors);
    }
    floors
}

fn parse_labels(response: &Value) -> Result<ParsedLabels> {
    let levels = response
        .get("levels")
        .and_then(Value::as_object)
        .context("labeler output missing `levels` object")?;
    let mut labels = HashMap::new();
    let mut errors = BTreeMap::new();
    let mut composition_stats = HashMap::new();
    for (key, level) in levels {
        if let Some(error) = level.get("error").and_then(Value::as_str) {
            errors.insert(key.clone(), error.to_string());
            continue;
        }
        let segments = level
            .get("segments")
            .and_then(Value::as_array)
            .context("labeler output missing semantic segments")?
            .iter()
            .map(|segment| {
                Ok(SemanticWork {
                    name: segment
                        .get("name")
                        .and_then(Value::as_str)
                        .context("semantic segment missing name")?
                        .to_string(),
                    flops: segment
                        .get("flops")
                        .and_then(Value::as_f64)
                        .context("semantic segment missing flops")?,
                    bytes: segment
                        .get("bytes")
                        .and_then(Value::as_f64)
                        .context("semantic segment missing bytes")?,
                    necessary_gpu_s: segment
                        .get("necessary")
                        .and_then(Value::as_f64)
                        .context("semantic segment missing necessary roofline")?,
                    compute_dtype: segment
                        .get("compute_dtype")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        labels.insert(
            key.clone(),
            IterationLabel {
                floors: Floors {
                    fused: level
                        .get("necessary")
                        .and_then(Value::as_f64)
                        .context("semantic level missing fused floor")?,
                    segmented: level
                        .get("segmented")
                        .and_then(Value::as_f64)
                        .context("semantic level missing segmented floor")?,
                },
                segments,
            },
        );
        if let Some(composition) = level.get("composition") {
            composition_stats.insert(
                key.clone(),
                CompositionStats {
                    unique_shapes: composition
                        .get("unique_shapes")
                        .and_then(Value::as_u64)
                        .context("composition missing unique_shapes")?,
                    iterations: composition
                        .get("iterations")
                        .and_then(Value::as_u64)
                        .context("composition missing iterations")?,
                    affine_bases: composition
                        .get("affine_bases")
                        .and_then(Value::as_u64)
                        .context("composition missing affine_bases")?,
                    direct_fallback_bases: composition
                        .get("direct_fallback_bases")
                        .and_then(Value::as_u64)
                        .context("composition missing direct_fallback_bases")?,
                },
            );
        }
    }
    Ok(ParsedLabels {
        labels,
        errors,
        composition_stats,
    })
}

/// Roll the per-worker totals up into the three level granularities the waterfall
/// draws. All `WorkloadTotals` fields are additive, so pool = Σ its workers and
/// cluster = Σ all — the roofline (a max) is applied per level by the labeler.
///
/// A pipelined pool is the exception: its stages each forward the same tokens, so
/// summing them would label every microbatch once per stage. Neither that pool nor
/// a cluster containing one is labelled; [`add_pipelined_rollups`] adds their stage
/// floors instead.
fn rollup_levels(
    by_worker: &HashMap<(String, u16), WorkloadTotals>,
    stages: &PipelineStages,
) -> HashMap<String, WorkloadTotals> {
    let mut levels: HashMap<String, WorkloadTotals> = HashMap::new();
    for ((pool_tag, worker_id), totals) in by_worker {
        if stages.is_empty() {
            levels.entry("cluster".to_string()).or_default().add(totals);
        }
        if !stages.contains_key(&(pool_tag.clone(), *worker_id)) {
            levels.entry(pool_tag.clone()).or_default().add(totals);
        }
        levels
            .entry(format!("{pool_tag}/{worker_id}"))
            .or_default()
            .add(totals);
    }
    levels
}

/// The pool and cluster floors [`rollup_levels`] leaves out of a pipelined run:
/// each pipelined pool is the sum of its stages' floors, and the cluster is the sum
/// of its pools' when every pool is pipelined. A cluster mixing pipelined and plain
/// pools has no composed floor. A scope with a missing member is left absent; the
/// member's own error is already reported.
fn add_pipelined_rollups(
    by_worker: &HashMap<(String, u16), WorkloadTotals>,
    stages: &PipelineStages,
    floors: &mut FloorsByLevel,
    errors: &mut BTreeMap<String, String>,
) {
    if stages.is_empty() {
        return;
    }
    let pools: BTreeSet<&str> = by_worker
        .keys()
        .map(|(pool_tag, _)| pool_tag.as_str())
        .collect();
    let pipelined: BTreeSet<&str> = stages
        .keys()
        .map(|(pool_tag, _)| pool_tag.as_str())
        .collect();
    for pool_tag in &pipelined {
        let mut pool_floors = Floors::default();
        let complete = by_worker
            .keys()
            .filter(|(worker_pool, _)| worker_pool == pool_tag)
            .all(
                |(_, worker_id)| match floors.get(&format!("{pool_tag}/{worker_id}")) {
                    Some(stage_floors) => {
                        pool_floors.add_scaled(*stage_floors, 1.0);
                        true
                    }
                    None => false,
                },
            );
        if complete {
            floors.insert(pool_tag.to_string(), pool_floors);
        }
    }
    if pools != pipelined {
        errors.insert(
            "cluster".to_string(),
            "no composed floor for a cluster mixing pipelined and plain pools".to_string(),
        );
        return;
    }
    let mut cluster_floors = Floors::default();
    for pool_tag in &pools {
        match floors.get(*pool_tag) {
            Some(pool_floors) => cluster_floors.add_scaled(*pool_floors, 1.0),
            None => return,
        }
    }
    floors.insert("cluster".to_string(), cluster_floors);
}

fn run_labeler_json(
    log_dir: &Path,
    levels: &HashMap<String, WorkloadTotals>,
    stages: &PipelineStages,
) -> Result<Value> {
    let request = build_request(levels, stages);
    run_labeler_request(log_dir, &request)
}

fn run_labeler_request(log_dir: &Path, request: &impl Serialize) -> Result<Value> {
    // The checkout that produced this run, not the one the analyzer runs from:
    // `raw/params.json` names its model config repo-relatively, so the labeler
    // must resolve it against the same tree the run was launched in.
    let root =
        owning_repo_root(log_dir).context("repo root not found for the labeler subprocess")?;
    let log_dir_abs: PathBuf = if log_dir.is_absolute() {
        log_dir.to_path_buf()
    } else {
        root.join(log_dir)
    };

    // The labeler's numpy work is small dense algebra. A default OpenBLAS pool
    // (128 threads on a 224-core host) spent ~95% of the labeler's CPU spinning
    // in `blas_thread_server` without shortening its wall time, oversubscribed
    // the host when a sweep analyzes runs in parallel, and made results drift
    // run to run (reduction order; up to 4e-8 relative). Its matrix products are
    // (shapes x ~8) @ (~8 x segments): one thread is within 0.14 s of the pool
    // even at a million shapes. A caller that sets either variable keeps it.
    let mut command = Command::new("uv");
    command
        .args(["run", "python", "-m", "model.work.floors"])
        .arg(&log_dir_abs);
    for variable in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"] {
        if std::env::var_os(variable).is_none() {
            command.env(variable, "1");
        }
    }
    let mut child = command
        .current_dir(&root)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("spawn `uv run python -m model.work.floors`")?;
    let request_bytes = serde_json::to_vec(request)?;
    let write_result = child
        .stdin
        .take()
        .context("labeler subprocess stdin unavailable")?
        .write_all(&request_bytes); // dropping the handle sends EOF
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err(anyhow!(
            "labeler floors exited {}: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    write_result.context("write labeler request to stdin")?;
    serde_json::from_slice(&output.stdout).context("parse labeler stdout as JSON")
}

fn build_request(levels: &HashMap<String, WorkloadTotals>, stages: &PipelineStages) -> Value {
    let mut level_json = Map::new();
    for (key, totals) in levels {
        level_json.insert(key.clone(), workload_json(totals));
    }
    let mut request = json!({ "levels": Value::Object(level_json) });
    if !stages.is_empty() {
        request["pipeline_stages"] = json!(pipeline_stages_json(stages));
    }
    request
}

/// `"<pool_tag>/<worker_id>"` -> `[start, end)` decoder layers, for every stage.
fn pipeline_stages_json(stages: &PipelineStages) -> BTreeMap<String, [u32; 2]> {
    stages
        .iter()
        .map(|((pool_tag, worker_id), stage)| {
            (
                format!("{pool_tag}/{worker_id}"),
                [stage.layers.0, stage.layers.1],
            )
        })
        .collect()
}

/// One worker's deduplicated shapes as parallel arrays: element `i` of every
/// array describes shape `i`. The labeler reads each field as one column, and the
/// request stops repeating nine key strings per shape — a 2000 s PD run sends
/// 1.6M shapes, which took 7.9 s to build as a `serde_json::Value` tree alone.
#[derive(Serialize)]
struct LockedComposition<'a> {
    occurrences: Vec<u64>,
    totals: WorkloadColumns<'a>,
}

#[derive(Serialize)]
struct WorkloadColumns<'a> {
    matmul_tokens: Vec<f64>,
    prefill_tokens: Vec<f64>,
    decode_passes: Vec<f64>,
    prefill_pairs: Vec<f64>,
    prefill_cached: Vec<f64>,
    decode_kv: Vec<f64>,
    prefill_requests: Vec<f64>,
    prefill_stateful_requests: Vec<f64>,
    speculative_geometry: Vec<&'a BTreeMap<String, f64>>,
    request_geometry: Vec<&'a BTreeMap<String, f64>>,
}

#[derive(Serialize)]
struct LockedRequest<'a> {
    locked_compositions: BTreeMap<String, LockedComposition<'a>>,
    /// Worker key -> the key of the identical composition sent in its place.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    composition_aliases: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pipeline_stages: BTreeMap<String, [u32; 2]>,
}

fn build_locked_request<'a>(
    shapes_by_worker: &'a HashMap<(String, u16), Vec<WeightedWorkload>>,
    stages: &PipelineStages,
) -> LockedRequest<'a> {
    // Every stage of a pipeline forwards the same microbatches, so its stages'
    // compositions are equal; send each distinct composition of a pool once.
    let mut worker_keys: Vec<&(String, u16)> = shapes_by_worker.keys().collect();
    worker_keys.sort();
    let mut sent: Vec<&(String, u16)> = Vec::new();
    let mut composition_aliases = BTreeMap::new();
    for worker_key in worker_keys {
        let shapes = &shapes_by_worker[worker_key];
        match sent
            .iter()
            .find(|sent_key| sent_key.0 == worker_key.0 && shapes_by_worker[**sent_key] == *shapes)
        {
            Some(sent_key) => {
                composition_aliases.insert(
                    format!("{}/{}", worker_key.0, worker_key.1),
                    format!("{}/{}", sent_key.0, sent_key.1),
                );
            }
            None => sent.push(worker_key),
        }
    }
    let locked_compositions = sent
        .into_iter()
        .map(|worker_key| (worker_key, &shapes_by_worker[worker_key]))
        .map(|((pool_tag, worker_id), shapes)| {
            let column = |field: fn(&WorkloadTotals) -> f64| {
                shapes.iter().map(|shape| field(&shape.totals)).collect()
            };
            let composition = LockedComposition {
                occurrences: shapes.iter().map(|shape| shape.occurrences).collect(),
                totals: WorkloadColumns {
                    matmul_tokens: column(|totals| totals.matmul_tokens),
                    prefill_tokens: column(|totals| totals.prefill_tokens),
                    decode_passes: column(|totals| totals.decode_passes),
                    prefill_pairs: column(|totals| totals.prefill_pairs),
                    prefill_cached: column(|totals| totals.prefill_cached),
                    decode_kv: column(|totals| totals.decode_kv),
                    prefill_requests: column(|totals| totals.prefill_requests),
                    prefill_stateful_requests: column(|totals| totals.prefill_stateful_requests),
                    speculative_geometry: shapes
                        .iter()
                        .map(|shape| &shape.totals.speculative_geometry)
                        .collect(),
                    request_geometry: shapes
                        .iter()
                        .map(|shape| &shape.totals.request_geometry)
                        .collect(),
                },
            };
            (format!("{pool_tag}/{worker_id}"), composition)
        })
        .collect();
    LockedRequest {
        locked_compositions,
        composition_aliases,
        pipeline_stages: pipeline_stages_json(stages),
    }
}

fn workload_json(totals: &WorkloadTotals) -> Value {
    json!({
        "matmul_tokens": totals.matmul_tokens,
        "prefill_tokens": totals.prefill_tokens,
        "decode_passes": totals.decode_passes,
        "prefill_pairs": totals.prefill_pairs,
        "prefill_cached": totals.prefill_cached,
        "decode_kv": totals.decode_kv,
        "prefill_requests": totals.prefill_requests,
        "prefill_stateful_requests": totals.prefill_stateful_requests,
        "speculative_geometry": totals.speculative_geometry,
        "request_geometry": totals.request_geometry,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use std::collections::{BTreeMap, HashMap};

    use super::{
        add_pipelined_rollups, build_locked_request, build_request, parse_labels, rollup_levels,
        rollup_locked_floors, Floors, FloorsByLevel, WorkerComposition,
    };
    use crate::conservation::workload::{WeightedWorkload, WorkloadTotals};
    use crate::optimality::pipeline::{PipelineStage, PipelineStages};

    fn tokens(matmul_tokens: f64) -> WorkloadTotals {
        WorkloadTotals {
            matmul_tokens,
            ..WorkloadTotals::default()
        }
    }

    /// `pool` as a pipeline of `ranges.len()` stages over those layer ranges.
    fn pipeline(pool: &str, ranges: &[(u32, u32)]) -> PipelineStages {
        ranges
            .iter()
            .enumerate()
            .map(|(index, &layers)| {
                (
                    (pool.to_string(), index as u16),
                    PipelineStage {
                        index: index as u16,
                        num_stages: ranges.len() as u16,
                        layers,
                    },
                )
            })
            .collect()
    }

    #[test]
    fn workload_payload_carries_stateful_prefill_requests() {
        let totals = WorkloadTotals {
            prefill_requests: 2.0,
            prefill_stateful_requests: 1.0,
            ..WorkloadTotals::default()
        };
        let payload = super::workload_json(&totals);
        assert_eq!(payload["prefill_requests"], 2.0);
        assert_eq!(payload["prefill_stateful_requests"], 1.0);
    }

    #[test]
    fn one_level_error_does_not_discard_other_labels() {
        let parsed = parse_labels(&json!({
            "levels": {
                "cluster": {"error": "heterogeneous models"},
                "main/0": {
                    "necessary": 2.0,
                    "segmented": 3.0,
                    "segments": [{
                        "name": "gemm",
                        "flops": 4.0,
                        "bytes": 5.0,
                        "compute_dtype": "fp8",
                        "necessary": 0.5
                    }],
                    "composition": {
                        "unique_shapes": 3,
                        "iterations": 9,
                        "affine_bases": 1,
                        "direct_fallback_bases": 0
                    }
                }
            }
        }))
        .unwrap();

        assert_eq!(parsed.errors["cluster"], "heterogeneous models");
        assert_eq!(parsed.labels["main/0"].floors.fused, 2.0);
        assert_eq!(parsed.labels["main/0"].segments[0].name, "gemm");
        assert_eq!(parsed.labels["main/0"].segments[0].necessary_gpu_s, 0.5);
        assert_eq!(
            parsed.labels["main/0"].segments[0].compute_dtype.as_deref(),
            Some("fp8")
        );
        let stats = parsed.composition_stats["main/0"];
        assert_eq!(stats.unique_shapes, 3);
        assert_eq!(stats.iterations, 9);
        assert_eq!(stats.affine_bases, 1);
        assert_eq!(stats.direct_fallback_bases, 0);
    }

    #[test]
    fn locked_floor_rollup_requires_complete_scopes_and_adds_worker_floors() {
        let expected = vec![
            ("main".to_string(), 0),
            ("main".to_string(), 1),
            ("decode".to_string(), 0),
        ];
        let composition = |fused, segmented| WorkerComposition {
            labels: Vec::new(),
            floors: Floors { fused, segmented },
        };
        let partial = std::collections::HashMap::from([
            (("main".to_string(), 0), composition(2.0, 3.0)),
            (("decode".to_string(), 0), composition(5.0, 7.0)),
        ]);
        let partial_floors = rollup_locked_floors(&expected, &partial);
        assert_eq!(partial_floors["main/0"].fused, 2.0);
        assert_eq!(partial_floors["decode"].fused, 5.0);
        assert!(!partial_floors.contains_key("main"));
        assert!(!partial_floors.contains_key("cluster"));

        let mut complete = partial;
        complete.insert(("main".to_string(), 1), composition(11.0, 13.0));
        let complete_floors = rollup_locked_floors(&expected, &complete);
        assert_eq!(complete_floors["main"].fused, 13.0);
        assert_eq!(complete_floors["cluster"].fused, 18.0);
        assert_eq!(complete_floors["cluster"].segmented, 23.0);
    }

    #[test]
    fn a_pipelined_pool_is_never_labelled_as_one_pooled_workload() {
        let by_worker = HashMap::from([
            (("pp".to_string(), 0), tokens(8.0)),
            (("pp".to_string(), 1), tokens(8.0)),
        ]);
        let plain = rollup_levels(&by_worker, &PipelineStages::new());
        assert_eq!(plain["pp"].matmul_tokens, 16.0);
        assert_eq!(plain["cluster"].matmul_tokens, 16.0);

        let stages = pipeline("pp", &[(0, 20), (20, 45)]);
        let levels = rollup_levels(&by_worker, &stages);
        let mut keys: Vec<&str> = levels.keys().map(String::as_str).collect();
        keys.sort();
        assert_eq!(keys, ["pp/0", "pp/1"]);
        let request = build_request(&levels, &stages);
        assert_eq!(
            request["pipeline_stages"]["pp/1"],
            serde_json::json!([20, 45])
        );
        assert!(build_request(&plain, &PipelineStages::new())
            .get("pipeline_stages")
            .is_none());
    }

    #[test]
    fn pipelined_pool_and_cluster_floors_are_the_sum_of_their_stages() {
        let by_worker = HashMap::from([
            (("pp".to_string(), 0), tokens(8.0)),
            (("pp".to_string(), 1), tokens(8.0)),
        ]);
        let stages = pipeline("pp", &[(0, 20), (20, 45)]);
        let stage_floors = |fused, segmented| Floors { fused, segmented };
        let mut floors: FloorsByLevel = BTreeMap::from([
            ("pp/0".to_string(), stage_floors(2.0, 3.0)),
            ("pp/1".to_string(), stage_floors(5.0, 7.0)),
        ])
        .into_iter()
        .collect();
        let mut errors = BTreeMap::new();
        add_pipelined_rollups(&by_worker, &stages, &mut floors, &mut errors);
        assert!(errors.is_empty());
        assert_eq!(floors["pp"].fused, 7.0);
        assert_eq!(floors["pp"].segmented, 10.0);
        assert_eq!(floors["cluster"].fused, 7.0);

        // A missing stage leaves its pool and the cluster absent, not undercounted.
        let mut partial: FloorsByLevel =
            BTreeMap::from([("pp/0".to_string(), stage_floors(2.0, 3.0))])
                .into_iter()
                .collect();
        add_pipelined_rollups(&by_worker, &stages, &mut partial, &mut errors);
        assert!(!partial.contains_key("pp") && !partial.contains_key("cluster"));

        // A plain pool beside a pipelined one has no composed cluster floor.
        let mut mixed_workers = by_worker.clone();
        mixed_workers.insert(("decode".to_string(), 0), tokens(1.0));
        let mut mixed = floors.clone();
        mixed.remove("cluster");
        add_pipelined_rollups(&mixed_workers, &stages, &mut mixed, &mut errors);
        assert!(!mixed.contains_key("cluster"));
        assert!(errors["cluster"].contains("mixing pipelined and plain pools"));
    }

    #[test]
    fn identical_locked_compositions_are_sent_once_per_pool() {
        let shapes = |matmul_tokens| {
            vec![WeightedWorkload {
                totals: tokens(matmul_tokens),
                occurrences: 3,
            }]
        };
        let shapes_by_worker = HashMap::from([
            (("pp".to_string(), 0), shapes(8.0)),
            (("pp".to_string(), 1), shapes(8.0)),
            (("pp".to_string(), 2), shapes(8.0)),
            (("dp".to_string(), 0), shapes(8.0)),
            (("dp".to_string(), 1), shapes(9.0)),
        ]);
        let stages = pipeline("pp", &[(0, 10), (10, 20), (20, 45)]);
        let request =
            serde_json::to_value(build_locked_request(&shapes_by_worker, &stages)).unwrap();
        let mut sent: Vec<&str> = request["locked_compositions"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        sent.sort();
        // Equal compositions in different pools are never aliased to each other.
        assert_eq!(sent, ["dp/0", "dp/1", "pp/0"]);
        assert_eq!(
            request["composition_aliases"],
            serde_json::json!({"pp/1": "pp/0", "pp/2": "pp/0"})
        );
        assert_eq!(
            request["pipeline_stages"]["pp/2"],
            serde_json::json!([20, 45])
        );

        let plain = HashMap::from([(("dp".to_string(), 0), shapes(8.0))]);
        let plain_request =
            serde_json::to_value(build_locked_request(&plain, &PipelineStages::new())).unwrap();
        assert!(plain_request.get("composition_aliases").is_none());
        assert!(plain_request.get("pipeline_stages").is_none());
    }
}
