//! `phase-breakdown` subject — where a deployment's GPU·seconds go inside one
//! sim-time window, split by iteration phase.
//!
//! It reuses the optimality subject's first two rungs and its balanced fold, but
//! restricted to a window `[t0, t1)` and cut by iteration class:
//!
//! - **Window.** A `cost_log` row belongs to the window when its `wall_start_ms`
//!   is in `[t0, t1)`; an iteration straddling `t1` counts whole, one straddling
//!   `t0` not at all. Without `--window-start-min/--window-end-min` the window is
//!   the run's first row start to its last row end.
//! - **Real** per worker = `(t1 - t0) × G_worker`, `G` read from `run_meta`
//!   (every rostered worker holds its GPUs for the whole window, even with no
//!   rows). **Busy** = `Σ total_time_ms × G` over window rows (exact).
//!   **Idle** = Real − Busy, per worker, so a PP stage's pipeline bubbles are idle
//!   on that stage. Because rows are assigned by start, idle can be off by at most
//!   one iteration per worker at each window edge.
//! - **Iteration class** from the row's `groups` (one struct per DP group):
//!   `prefill` (some group has prefill tokens, none has decode requests),
//!   `decode` (the reverse), `mixed` (both appear, in one group or across
//!   groups), `empty` (neither). PP stages and PD decode pools fall out of the same
//!   rule; nothing branches on the deployment.
//! - **Balanced** per class = the optimality R2 fold of every window row
//!   ([`BalancedFold`]: rank `Max` → mean, stream `Parallel` kept); **imbalance**
//!   = Busy − Balanced on the class's rows. Every row is folded (no stride
//!   sampling), so Busy, Balanced and their per-location attribution are exact over
//!   the window and `idle + Σ_class (imbalance + Σ_kind balanced) = Real`.
//! - **Kernel attribution.** The fold attributes each row's balanced time to its
//!   leaves; leaves pool by manifest `name` into locations (as in optimality) and
//!   roll up to a kernel group: the leaf `kind`, with `mhc_*` and `moe_ep_*`
//!   merged and every draft-model leaf grouped as `draft`.
//! - **Leaf phase.** A location is `prefill` when its name or kind carries a
//!   `prefill` token, `decode` when it carries `decode` / `verify` / `commit` or
//!   lives under a draft model, else `shared` (MoE, mHC, GEMMs over the merged
//!   batch). Mixed rows report this split instead of pro-rating shared leaves.
//! - **Tokens.** Output tokens in the window from `request_state`
//!   `decode_tokens_cum` (emitted tokens, linear between its ticks); computed
//!   prefill tokens from `cost_log` `groups.prefill_tokens` on window rows, counted
//!   once per pipeline (its last stage only).

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{anyhow, Context, Result};
use arrow_array::{Array, ListArray, StructArray};
use datafusion::prelude::SessionContext;
use futures_util::StreamExt;
use serde_json::{json, Map, Value};

use crate::io::{
    read_cost_log_coverage, read_cost_manifests, read_run_meta, read_worker_gpu_counts,
    resolve_artifact_path, SCHEMA_VERSION,
};
use crate::session::{
    col, collect, column_f64, register_cost_log, register_if_exists, require_columns, value_f64,
    COST_LOG_TABLE,
};
use crate::trace::manifest::BalancedFold;

use super::fold::{list_f32_column, string_column};
use super::pipeline::pipeline_stages;

const COST_COLS: &[&str] = &[
    "pool_tag",
    "worker_id",
    "section",
    "wall_start_ms",
    "total_time_ms",
    "groups",
    "slot_time_ms",
];

/// Iteration classes, in report order.
pub(crate) const CLASSES: [&str; 4] = ["prefill", "decode", "mixed", "empty"];
const PREFILL: usize = 0;
const DECODE: usize = 1;
const MIXED: usize = 2;
const EMPTY: usize = 3;

/// Leaf phases, in report order.
pub(crate) const LEAF_PHASES: [&str; 3] = ["prefill", "decode", "shared"];

/// Manifest path segments that mark a draft (speculative proposer) model.
const DRAFT_SEGMENTS: [&str; 7] = [
    "draft", "drafter", "proposer", "dflash", "dflash2", "mtp", "eagle",
];
/// Name / kind tokens of a decode-only leaf: the target decode or verify pass and
/// the commit of its accepted state.
const DECODE_TOKENS: [&str; 3] = ["decode", "verify", "commit"];

/// Locations shown per (pool, class) in the report's `top_locations`.
const TOP_LOCATIONS: usize = 20;

/// One interned location (manifest leaf name) with its rollup group and phase.
struct Location {
    name: String,
    kind: String,
    group: String,
    phase: usize,
}

/// Window-row totals for one (worker, class).
#[derive(Clone, Default)]
struct ClassAccumulator {
    rows: u64,
    busy_ms: f64,
    balanced_ms: f64,
    /// Busy of rows whose section has no manifest: counted, not folded.
    unfolded_busy_ms: f64,
    prefill_tokens: f64,
    decode_requests: f64,
    /// Σ over rows of the number of groups with prefill tokens / decode requests.
    groups_prefilling: f64,
    groups_decoding: f64,
    groups: f64,
    /// Σ over rows with prefill of `max / mean` prefill tokens, the mean taken
    /// over all groups and over the prefilling groups only.
    prefill_skew_sum: f64,
    prefill_active_skew_sum: f64,
    prefill_skew_rows: u64,
}

struct WorkerAccumulator {
    pool_tag: String,
    worker_id: u16,
    gpu_count: f64,
    stage: Option<(u16, u16)>,
    classes: [ClassAccumulator; 4],
    /// Balanced ms by `[class][location]`.
    location_ms: [Vec<f64>; 4],
}

pub async fn run_phase_breakdown(
    ctx: &SessionContext,
    log_dir: &Path,
    window_ms: Option<(f64, f64)>,
) -> Result<(Value, Value)> {
    if !register_cost_log(ctx, log_dir).await? {
        let reason = read_cost_log_coverage(log_dir).absent_reason();
        return Ok(unavailable(log_dir, reason));
    }
    require_columns(ctx, COST_LOG_TABLE, COST_COLS).await?;
    let manifests_by_worker = match read_cost_manifests(log_dir) {
        Ok(manifests) => manifests,
        Err(error) => {
            let reason = format!("cost_manifest/ unreadable ({error:#}); needed to fold rows");
            return Ok(unavailable(log_dir, &reason));
        }
    };
    let mut caveats: Vec<String> = Vec::new();
    let coverage = read_cost_log_coverage(log_dir);
    let weight = coverage.weight();

    // Locations: interned by manifest leaf name across workers and sections.
    let mut locations: Vec<Location> = Vec::new();
    let mut location_id_by_name: HashMap<String, usize> = HashMap::new();
    let mut slot_locations: HashMap<(String, u16, String), Vec<usize>> = HashMap::new();
    for ((pool_tag, worker_id), manifest_doc) in &manifests_by_worker {
        for section in &manifest_doc.sections {
            let ids = section
                .manifest
                .slots
                .iter()
                .map(|leaf| {
                    *location_id_by_name
                        .entry(leaf.name.clone())
                        .or_insert_with(|| {
                            locations.push(Location {
                                name: leaf.name.clone(),
                                kind: leaf.kind.clone(),
                                group: kernel_group(&leaf.name, &leaf.kind),
                                phase: leaf_phase(&leaf.name, &leaf.kind),
                            });
                            locations.len() - 1
                        })
                })
                .collect();
            slot_locations.insert((pool_tag.clone(), *worker_id, section.section.clone()), ids);
        }
    }
    let stages = match pipeline_stages(&manifests_by_worker) {
        Ok(stages) => stages,
        Err(error) => {
            caveats.push(format!(
                "pipeline stages unreadable ({error:#}); prefill tokens count every worker"
            ));
            Default::default()
        }
    };

    // Workers: the run_meta roster (GPU counts), plus any cost_log-only worker.
    let mut workers: Vec<WorkerAccumulator> = Vec::new();
    let mut worker_index: HashMap<(String, u16), usize> = HashMap::new();
    let roster = read_worker_gpu_counts(log_dir);
    if roster.is_none() {
        caveats.push("no run_meta worker roster; every worker counts as 1 GPU".to_string());
    }
    let num_locations = locations.len();
    let add_worker = |workers: &mut Vec<WorkerAccumulator>,
                      worker_index: &mut HashMap<(String, u16), usize>,
                      pool_tag: &str,
                      id: u16,
                      g: f64| {
        let key = (pool_tag.to_string(), id);
        if let Some(&index) = worker_index.get(&key) {
            return index;
        }
        workers.push(WorkerAccumulator {
            pool_tag: pool_tag.to_string(),
            worker_id: id,
            gpu_count: g,
            stage: stages
                .get(&key)
                .map(|stage| (stage.index, stage.num_stages)),
            classes: Default::default(),
            location_ms: std::array::from_fn(|_| vec![0.0; num_locations]),
        });
        worker_index.insert(key, workers.len() - 1);
        workers.len() - 1
    };
    for (pool_tag, worker_id, gpu_count) in roster.unwrap_or_default() {
        add_worker(
            &mut workers,
            &mut worker_index,
            &pool_tag,
            worker_id,
            gpu_count.max(1) as f64,
        );
    }

    let (t0, t1, window_source) = match window_ms {
        Some((start, end)) => (start, end, "cli"),
        None => {
            let batches = collect(
                ctx,
                "SELECT MIN(wall_start_ms) AS t0, MAX(wall_start_ms + total_time_ms) AS t1 \
                 FROM cost_log",
            )
            .await?;
            let batch = batches.first().context("empty window query")?;
            (
                value_f64(col(batch, "t0")?, 0)?,
                value_f64(col(batch, "t1")?, 0)?,
                "run",
            )
        }
    };
    if !(t1 > t0) {
        return Ok(unavailable(
            log_dir,
            &format!("empty window [{t0}, {t1}) ms"),
        ));
    }

    // One streamed pass over the window rows: classify, add busy, fold.
    let sql = format!(
        "SELECT CAST(pool_tag AS VARCHAR) AS pool_tag, worker_id, \
                CAST(section AS VARCHAR) AS section, total_time_ms, groups, slot_time_ms \
         FROM cost_log WHERE wall_start_ms >= {t0:?} AND wall_start_ms < {t1:?}"
    );
    let mut stream = ctx
        .sql(&sql)
        .await
        .with_context(|| format!("sql planning failed: {sql}"))?
        .execute_stream()
        .await
        .with_context(|| format!("sql execution failed: {sql}"))?;
    let mut balanced_fold = BalancedFold::<1>::default();
    let mut unknown_workers = 0usize;
    while let Some(batch) = stream.next().await {
        let batch = batch.context("phase-breakdown cost_log stream failed")?;
        let pool_tags = string_column(&batch, "pool_tag")?;
        let worker_ids = column_f64(col(&batch, "worker_id")?)?;
        let sections = string_column(&batch, "section")?;
        let total_times = column_f64(col(&batch, "total_time_ms")?)?;
        let (offsets, times) = list_f32_column(&batch, "slot_time_ms")?;
        let groups = GroupColumns::new(&batch)?;
        let mut cached: Option<((String, u16, String), usize)> = None;
        for row in 0..batch.num_rows() {
            let pool_tag = pool_tags.value(row);
            let worker_id = worker_ids[row] as u16;
            let section = sections.value(row);
            let index = match &cached {
                Some((key, index))
                    if key.0 == pool_tag && key.1 == worker_id && key.2 == section =>
                {
                    *index
                }
                _ => {
                    let key = (pool_tag.to_string(), worker_id);
                    if !worker_index.contains_key(&key) {
                        unknown_workers += 1;
                    }
                    let index =
                        add_worker(&mut workers, &mut worker_index, pool_tag, worker_id, 1.0);
                    cached = Some((
                        (pool_tag.to_string(), worker_id, section.to_string()),
                        index,
                    ));
                    index
                }
            };
            let shape = groups.row_shape(row);
            let class = shape.class();
            let busy_ms = total_times[row].max(0.0);
            let worker = &mut workers[index];
            let acc = &mut worker.classes[class];
            acc.rows += 1;
            acc.busy_ms += busy_ms;
            acc.prefill_tokens += shape.prefill_tokens;
            acc.decode_requests += shape.decode_requests;
            acc.groups_prefilling += shape.groups_prefilling as f64;
            acc.groups_decoding += shape.groups_decoding as f64;
            acc.groups += shape.groups as f64;
            if shape.prefill_tokens > 0.0 && shape.groups > 0 {
                let mean = shape.prefill_tokens / shape.groups as f64;
                acc.prefill_skew_sum += shape.max_prefill_tokens / mean;
                let active_mean = shape.prefill_tokens / shape.groups_prefilling as f64;
                acc.prefill_active_skew_sum += shape.max_prefill_tokens / active_mean;
                acc.prefill_skew_rows += 1;
            }
            let manifest_doc = manifests_by_worker.get(&(pool_tag.to_string(), worker_id));
            let section_key = (pool_tag.to_string(), worker_id, section.to_string());
            let (Some(manifest), Some(slot_ids)) = (
                manifest_doc.and_then(|doc| doc.section(section)),
                slot_locations.get(&section_key),
            ) else {
                acc.unfolded_busy_ms += busy_ms;
                continue;
            };
            if manifest.nodes.is_empty() {
                acc.unfolded_busy_ms += busy_ms;
                continue;
            }
            let (start, end) = (offsets[row] as usize, offsets[row + 1] as usize);
            let row_times = &times.values()[start..end];
            let location_ms = &mut worker.location_ms[class];
            let [balanced] = balanced_fold.fold(
                manifest,
                0,
                1.0,
                &|slot| [row_times.get(slot).copied().unwrap_or(0.0) as f64],
                &mut |slot, [contribution]| {
                    if let Some(&location) = slot_ids.get(slot) {
                        location_ms[location] += contribution;
                    }
                },
            );
            worker.classes[class].balanced_ms += balanced;
        }
    }
    if unknown_workers > 0 {
        caveats.push(format!(
            "{unknown_workers} cost_log worker(s) absent from run_meta's roster count as 1 GPU"
        ));
    }

    let tokens = window_tokens(ctx, log_dir, t0, t1, &workers).await?;
    let (num_gpus, gpu_name) = read_run_meta(log_dir).unwrap_or((0, String::new()));
    let window_s = (t1 - t0) / 1000.0;

    // Per-worker entries, then pool and cluster sums of the same shape.
    let worker_entries: Vec<Value> = workers
        .iter()
        .map(|worker| {
            let mut entry = scope_json(
                std::slice::from_ref(worker),
                &locations,
                window_s,
                weight,
                false,
            );
            let object = entry.as_object_mut().expect("scope json is an object");
            object.insert("pool_tag".into(), json!(worker.pool_tag));
            object.insert("worker_id".into(), json!(worker.worker_id));
            object.insert(
                "pipeline_stage".into(),
                worker
                    .stage
                    .map_or(Value::Null, |(index, of)| json!({"index": index, "of": of})),
            );
            entry
        })
        .collect();
    let mut pools: BTreeMap<&str, Vec<&WorkerAccumulator>> = BTreeMap::new();
    for worker in &workers {
        pools.entry(&worker.pool_tag).or_default().push(worker);
    }
    let pool_entries: Vec<Value> = pools
        .iter()
        .map(|(pool_tag, members)| {
            let owned: Vec<WorkerAccumulator> = members.iter().map(|w| clone_worker(w)).collect();
            let mut entry = scope_json(&owned, &locations, window_s, weight, true);
            let object = entry.as_object_mut().expect("scope json is an object");
            object.insert("pool_tag".into(), json!(pool_tag));
            object.insert("num_workers".into(), json!(members.len()));
            entry
        })
        .collect();
    let cluster = scope_json(&workers, &locations, window_s, weight, true);
    let normalized = normalized_json(&cluster, &tokens);
    let kernel_group_order = kernel_group_order(&cluster);

    let meta = json!({
        "log_dir": log_dir.display().to_string(),
        "gpu_name": gpu_name,
        "num_gpus": num_gpus,
        "window_ms": [t0, t1],
        "window_source": window_source,
        "window_s": window_s,
        "cost_log_weight": weight,
        "available": true,
    });
    let report = json!({
        "schema_version": SCHEMA_VERSION,
        "meta": meta,
        "available": true,
        "cluster": cluster,
        "pools": pool_entries,
        "workers": worker_entries,
        "tokens": tokens,
        "normalized": normalized,
        "caveats": caveats,
        "definitions": definitions(),
    });
    let payload = json!({
        "schema_version": SCHEMA_VERSION,
        "meta": meta,
        "classes": CLASSES,
        "leaf_phases": LEAF_PHASES,
        "kernel_groups": kernel_group_order,
        "cluster": strip_top_locations(&cluster),
        "pools": pool_entries.iter().map(strip_top_locations).collect::<Vec<_>>(),
        "workers": worker_entries.iter().map(strip_top_locations).collect::<Vec<_>>(),
        "tokens": report["tokens"].clone(),
        "normalized": report["normalized"].clone(),
        "definitions": definitions(),
    });
    Ok((report, payload))
}

/// The four group fields one row's class and shape need, read by list offsets.
struct GroupColumns {
    offsets: Vec<i32>,
    prefill_tokens: Vec<f64>,
    decode_requests: Vec<f64>,
}

#[derive(Clone, Copy, Default)]
struct RowShape {
    prefill_tokens: f64,
    decode_requests: f64,
    max_prefill_tokens: f64,
    groups: usize,
    groups_prefilling: usize,
    groups_decoding: usize,
}

impl RowShape {
    fn class(&self) -> usize {
        match (self.groups_prefilling > 0, self.groups_decoding > 0) {
            (true, false) => PREFILL,
            (false, true) => DECODE,
            (true, true) => MIXED,
            (false, false) => EMPTY,
        }
    }
}

impl GroupColumns {
    fn new(batch: &arrow_array::RecordBatch) -> Result<Self> {
        let list = col(batch, "groups")?
            .as_any()
            .downcast_ref::<ListArray>()
            .ok_or_else(|| anyhow!("`groups` is not a List array"))?;
        let structs = list
            .values()
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| anyhow!("`groups` elements are not Structs"))?;
        let field = |name: &str| -> Result<Vec<f64>> {
            column_f64(
                structs
                    .column_by_name(name)
                    .ok_or_else(|| anyhow!("`groups` struct missing field `{name}`"))?,
            )
        };
        Ok(Self {
            offsets: list.value_offsets().to_vec(),
            prefill_tokens: field("prefill_tokens")?,
            decode_requests: field("decode_request_count")?,
        })
    }

    fn row_shape(&self, row: usize) -> RowShape {
        let (start, end) = (self.offsets[row] as usize, self.offsets[row + 1] as usize);
        let mut shape = RowShape {
            groups: end - start,
            ..RowShape::default()
        };
        for group in start..end {
            let prefill = self.prefill_tokens[group];
            let decode = self.decode_requests[group];
            shape.prefill_tokens += prefill;
            shape.decode_requests += decode;
            shape.max_prefill_tokens = shape.max_prefill_tokens.max(prefill);
            shape.groups_prefilling += usize::from(prefill > 0.0);
            shape.groups_decoding += usize::from(decode > 0.0);
        }
        shape
    }
}

fn clone_worker(worker: &WorkerAccumulator) -> WorkerAccumulator {
    WorkerAccumulator {
        pool_tag: worker.pool_tag.clone(),
        worker_id: worker.worker_id,
        gpu_count: worker.gpu_count,
        stage: worker.stage,
        classes: worker.classes.clone(),
        location_ms: worker.location_ms.clone(),
    }
}

/// GPU·s of one scope (a worker, a pool, the cluster): Real / Busy / idle and,
/// per class, imbalance + balanced by kernel group and by leaf phase.
fn scope_json(
    workers: &[WorkerAccumulator],
    locations: &[Location],
    window_s: f64,
    weight: f64,
    with_shape_means: bool,
) -> Value {
    let gpu_count: f64 = workers.iter().map(|w| w.gpu_count).sum();
    let real = window_s * gpu_count;
    let mut busy_total = 0.0;
    let mut classes = Map::new();
    let mut check_sum = 0.0;
    for (class, class_name) in CLASSES.iter().enumerate() {
        let mut busy = 0.0;
        let mut balanced = 0.0;
        let mut unfolded = 0.0;
        let mut rows = 0u64;
        let mut acc = ClassAccumulator::default();
        let mut location_gpu_s = vec![0.0; locations.len()];
        for worker in workers {
            let c = &worker.classes[class];
            let g = worker.gpu_count * weight / 1000.0;
            busy += c.busy_ms * g;
            balanced += c.balanced_ms * g;
            unfolded += c.unfolded_busy_ms * g;
            rows += c.rows;
            acc.prefill_tokens += c.prefill_tokens;
            acc.decode_requests += c.decode_requests;
            acc.groups_prefilling += c.groups_prefilling;
            acc.groups_decoding += c.groups_decoding;
            acc.groups += c.groups;
            acc.prefill_skew_sum += c.prefill_skew_sum;
            acc.prefill_active_skew_sum += c.prefill_active_skew_sum;
            acc.prefill_skew_rows += c.prefill_skew_rows;
            for (location, ms) in worker.location_ms[class].iter().enumerate() {
                location_gpu_s[location] += ms * g;
            }
        }
        busy_total += busy;
        // Imbalance excludes rows that could not be folded (no manifest): their
        // busy is reported as `unfolded`, not as imbalance.
        let imbalance = busy - balanced - unfolded;
        let mut kernel_groups: BTreeMap<&str, f64> = BTreeMap::new();
        let mut phase_split = [0.0; 3];
        let mut phase_groups: [BTreeMap<&str, f64>; 3] = Default::default();
        for (location, value) in location_gpu_s.iter().enumerate() {
            if *value == 0.0 {
                continue;
            }
            let loc = &locations[location];
            *kernel_groups.entry(&loc.group).or_default() += value;
            phase_split[loc.phase] += value;
            *phase_groups[loc.phase].entry(&loc.group).or_default() += value;
        }
        let attributed: f64 = kernel_groups.values().sum();
        check_sum += imbalance + attributed + unfolded;
        let mut top: Vec<(usize, f64)> = location_gpu_s
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, value)| *value > 0.0)
            .collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        top.truncate(TOP_LOCATIONS);
        let mut entry = json!({
            "rows": (rows as f64 * weight).round(),
            "busy_gpu_s": busy,
            "balanced_gpu_s": balanced,
            "imbalance_gpu_s": imbalance,
            "unfolded_gpu_s": unfolded,
            "kernel_groups_gpu_s": kernel_groups,
            "leaf_phase_gpu_s": {
                "prefill": phase_split[0], "decode": phase_split[1], "shared": phase_split[2],
            },
            "leaf_phase_kernel_groups_gpu_s": {
                "prefill": phase_groups[0], "decode": phase_groups[1], "shared": phase_groups[2],
            },
            "prefill_tokens": acc.prefill_tokens * weight,
            "decode_requests": acc.decode_requests * weight,
            "top_locations": top.iter().map(|(location, value)| json!({
                "name": locations[*location].name,
                "kind": locations[*location].kind,
                "group": locations[*location].group,
                "leaf_phase": LEAF_PHASES[locations[*location].phase],
                "gpu_s": value,
            })).collect::<Vec<_>>(),
        });
        if with_shape_means || workers.len() == 1 {
            let n = rows.max(1) as f64;
            let object = entry.as_object_mut().expect("class entry is an object");
            object.insert(
                "mean_groups_prefilling".into(),
                json!(acc.groups_prefilling / n),
            );
            object.insert(
                "mean_groups_decoding".into(),
                json!(acc.groups_decoding / n),
            );
            object.insert("mean_groups".into(), json!(acc.groups / n));
            object.insert(
                "mean_prefill_max_over_mean".into(),
                json!(if acc.prefill_skew_rows > 0 {
                    acc.prefill_skew_sum / acc.prefill_skew_rows as f64
                } else {
                    0.0
                }),
            );
            object.insert(
                "mean_prefill_max_over_active_mean".into(),
                json!(if acc.prefill_skew_rows > 0 {
                    acc.prefill_active_skew_sum / acc.prefill_skew_rows as f64
                } else {
                    0.0
                }),
            );
            // Mean iteration length of one worker's row (ms of wall time).
            let busy_ms_rows: f64 = workers.iter().map(|w| w.classes[class].busy_ms).sum();
            object.insert("mean_iteration_ms".into(), json!(busy_ms_rows / n));
        }
        classes.insert((*class_name).to_string(), entry);
    }
    let idle = real - busy_total;
    check_sum += idle;
    json!({
        "gpu_count": gpu_count,
        "real_gpu_s": real,
        "busy_gpu_s": busy_total,
        "idle_gpu_s": idle,
        "classes": classes,
        // idle + Σ_class (imbalance + Σ kernel groups + unfolded) − Real; 0 up to
        // floating-point rounding by construction.
        "closure_error_gpu_s": check_sum - real,
    })
}

fn strip_top_locations(scope: &Value) -> Value {
    let mut scope = scope.clone();
    if let Some(classes) = scope.get_mut("classes").and_then(Value::as_object_mut) {
        for class in classes.values_mut() {
            if let Some(object) = class.as_object_mut() {
                object.remove("top_locations");
            }
        }
    }
    scope
}

/// Kernel groups ordered by their cluster GPU·s over all classes (largest first).
fn kernel_group_order(cluster: &Value) -> Vec<String> {
    let mut totals: BTreeMap<String, f64> = BTreeMap::new();
    if let Some(classes) = cluster["classes"].as_object() {
        for class in classes.values() {
            if let Some(groups) = class["kernel_groups_gpu_s"].as_object() {
                for (group, value) in groups {
                    *totals.entry(group.clone()).or_default() += value.as_f64().unwrap_or(0.0);
                }
            }
        }
    }
    let mut ordered: Vec<(String, f64)> = totals.into_iter().collect();
    ordered.sort_by(|a, b| b.1.total_cmp(&a.1));
    ordered.into_iter().map(|(group, _)| group).collect()
}

/// Output and computed-prefill tokens finished inside the window.
async fn window_tokens(
    ctx: &SessionContext,
    log_dir: &Path,
    t0: f64,
    t1: f64,
    workers: &[WorkerAccumulator],
) -> Result<Value> {
    // Computed prefill: Σ groups.prefill_tokens on window rows; a pipeline's
    // stages all forward the same tokens, so only its last stage counts.
    let mut computed_prefill = 0.0;
    let mut decode_requests = 0.0;
    for worker in workers {
        let counts_prefill = worker.stage.is_none_or(|(index, of)| index + 1 == of);
        for class in &worker.classes {
            if counts_prefill {
                computed_prefill += class.prefill_tokens;
            }
            decode_requests += class.decode_requests;
        }
    }
    let weight = read_cost_log_coverage(log_dir).weight();
    let mut tokens = json!({
        "computed_prefill_tokens": computed_prefill * weight,
        "computed_prefill_source": "cost_log groups.prefill_tokens on window rows (pipelines: last stage)",
        "decode_request_steps": decode_requests * weight,
        "output_tokens": Value::Null,
        "output_source": "request_state decode_tokens_cum(t1) - decode_tokens_cum(t0), linear between ticks",
        "request_state_prefill_tokens": Value::Null,
    });
    let path = resolve_artifact_path(log_dir, "request_state.parquet");
    if !register_if_exists(ctx, "state", path).await? {
        return Ok(tokens);
    }
    let batches = collect(
        ctx,
        "SELECT logging_time, decode_tokens_cum, prefill_tokens_cum FROM state ORDER BY logging_time",
    )
    .await?;
    let mut samples: Vec<(f64, f64, f64)> = Vec::new();
    for batch in &batches {
        let times = column_f64(col(batch, "logging_time")?)?;
        let decode = column_f64(col(batch, "decode_tokens_cum")?)?;
        let prefill = column_f64(col(batch, "prefill_tokens_cum")?)?;
        for row in 0..batch.num_rows() {
            samples.push((times[row], decode[row], prefill[row]));
        }
    }
    if let (Some(d0), Some(d1)) = (
        interpolate(&samples, t0, |s| s.1),
        interpolate(&samples, t1, |s| s.1),
    ) {
        tokens["output_tokens"] = json!(d1 - d0);
    }
    if let (Some(p0), Some(p1)) = (
        interpolate(&samples, t0, |s| s.2),
        interpolate(&samples, t1, |s| s.2),
    ) {
        tokens["request_state_prefill_tokens"] = json!(p1 - p0);
    }
    Ok(tokens)
}

/// Linear interpolation of a cumulative counter at `t`, clamped to the series ends.
fn interpolate(
    samples: &[(f64, f64, f64)],
    t: f64,
    value: impl Fn(&(f64, f64, f64)) -> f64,
) -> Option<f64> {
    let first = samples.first()?;
    let last = samples.last()?;
    if t <= first.0 {
        return Some(value(first));
    }
    if t >= last.0 {
        return Some(value(last));
    }
    let upper = samples.partition_point(|sample| sample.0 <= t);
    let (a, b) = (&samples[upper - 1], &samples[upper]);
    let span = b.0 - a.0;
    let fraction = if span > 0.0 { (t - a.0) / span } else { 0.0 };
    Some(value(a) + fraction * (value(b) - value(a)))
}

/// GPU·s per 1M output tokens and per 1M computed prefill tokens.
fn normalized_json(cluster: &Value, tokens: &Value) -> Value {
    let per_million = |gpu_s: f64, count: Option<f64>| match count {
        Some(count) if count > 0.0 => json!(gpu_s / count * 1e6),
        _ => Value::Null,
    };
    let output = tokens["output_tokens"].as_f64();
    let prefill = tokens["computed_prefill_tokens"].as_f64();
    let mut by_class = Map::new();
    for class in CLASSES {
        let busy = cluster["classes"][class]["busy_gpu_s"]
            .as_f64()
            .unwrap_or(0.0);
        by_class.insert(
            class.to_string(),
            json!({
                "busy_per_1m_output_tokens": per_million(busy, output),
                "busy_per_1m_prefill_tokens": per_million(busy, prefill),
            }),
        );
    }
    let real = cluster["real_gpu_s"].as_f64().unwrap_or(0.0);
    let idle = cluster["idle_gpu_s"].as_f64().unwrap_or(0.0);
    json!({
        "real_per_1m_output_tokens": per_million(real, output),
        "real_per_1m_prefill_tokens": per_million(real, prefill),
        "idle_per_1m_output_tokens": per_million(idle, output),
        "classes": by_class,
    })
}

/// Rollup group of one leaf: its kind, with the mHC and MoE-EP families merged
/// and every leaf of a draft model grouped as `draft`.
pub(crate) fn kernel_group(name: &str, kind: &str) -> String {
    if is_draft(name) {
        "draft".to_string()
    } else if kind.starts_with("mhc_") {
        "mhc_*".to_string()
    } else if kind.starts_with("moe_ep_") {
        "moe_ep_* exchange".to_string()
    } else {
        kind.to_string()
    }
}

/// Phase a leaf belongs to (index into [`LEAF_PHASES`]).
pub(crate) fn leaf_phase(name: &str, kind: &str) -> usize {
    if is_draft(name) {
        return 1;
    }
    let tokens = || {
        name.split(['.', '_'])
            .chain(kind.split(['.', '_']))
            .map(str::to_ascii_lowercase)
    };
    let prefill = tokens().any(|token| token == "prefill");
    let decode = tokens().any(|token| DECODE_TOKENS.contains(&token.as_str()));
    match (prefill, decode) {
        (true, false) => 0,
        (false, true) => 1,
        _ => 2,
    }
}

fn is_draft(name: &str) -> bool {
    name.split('.').any(|segment| {
        let segment = segment.to_ascii_lowercase();
        DRAFT_SEGMENTS.contains(&segment.as_str())
    })
}

pub(crate) fn definitions() -> Value {
    json!({
        "window": "cost_log rows with wall_start_ms in [t0, t1); a row straddling t1 counts whole",
        "real_gpu_s": "(t1 - t0) x G_worker, G from run_meta, summed over the scope's workers",
        "busy_gpu_s": "sum of total_time_ms x G over window rows",
        "idle_gpu_s": "real - busy (per worker; PP pipeline bubbles are idle on their stage)",
        "classes": "per row from groups: prefill (prefill tokens, no decode requests), decode (the reverse), mixed (both), empty (neither)",
        "mean_prefill_max_over_mean": "per row with prefill, max group prefill tokens / mean over all groups; averaged over rows",
        "mean_prefill_max_over_active_mean": "the same with the mean over prefilling groups only",
        "balanced_gpu_s": "optimality R2 balanced fold (rank Max -> mean, Parallel kept) of every window row",
        "imbalance_gpu_s": "busy - balanced - unfolded on the class's rows",
        "unfolded_gpu_s": "busy of rows whose section has no manifest (not attributed)",
        "kernel_groups_gpu_s": "balanced GPU·s attributed to leaves, rolled up by kind (mhc_* and moe_ep_* merged, draft-model leaves as draft)",
        "leaf_phase_gpu_s": "the same balanced GPU·s split by leaf phase: prefill / decode (decode, verify, commit, draft) / shared",
        "output_tokens": "request_state decode_tokens_cum difference over the window (emitted tokens)",
        "computed_prefill_tokens": "sum of groups.prefill_tokens on window rows, last PP stage only",
        "closure_error_gpu_s": "idle + sum over classes of (imbalance + kernel groups + unfolded) - real",
    })
}

fn unavailable(log_dir: &Path, reason: &str) -> (Value, Value) {
    (
        json!({
            "schema_version": SCHEMA_VERSION,
            "meta": {"log_dir": log_dir.display().to_string()},
            "available": false,
            "reason": reason,
            "definitions": definitions(),
        }),
        json!({
            "schema_version": SCHEMA_VERSION,
            "meta": {"log_dir": log_dir.display().to_string(), "available": false, "reason": reason},
            "classes": CLASSES,
            "leaf_phases": LEAF_PHASES,
            "kernel_groups": [],
            "pools": [],
            "workers": [],
        }),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_schema::{DataType, Field, Schema};
    use datafusion::{arrow::json::ReaderBuilder, prelude::SessionContext};
    use serde_json::json;

    use super::{interpolate, kernel_group, leaf_phase, run_phase_breakdown};

    fn batch(schema: Schema, rows: &[serde_json::Value]) -> arrow_array::RecordBatch {
        let text: String = rows.iter().map(|row| format!("{row}\n")).collect();
        ReaderBuilder::new(Arc::new(schema))
            .build(text.as_bytes())
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
    }

    /// Two DP ranks (`Max`) plus one shared leaf, G = 2. A mixed row and a
    /// decode row fall in the window, a third row after it. Every number below is
    /// hand-folded from the tree: `total = max(rank0, rank1) + shared`,
    /// `balanced = mean(rank0, rank1) + shared`.
    #[tokio::test]
    async fn window_classes_fold_and_close_to_real() {
        let dir = tempfile::tempdir().unwrap();
        let raw = dir.path().join("raw");
        std::fs::create_dir_all(raw.join("cost_manifest")).unwrap();
        let leaf =
            |name: &str, kind: &str| json!({"name": name, "kind": kind, "kernel_config": {}});
        std::fs::write(
            raw.join("cost_manifest/worker_main_0.json"),
            json!({"sections": [{
                "section": "iter",
                "slots": [
                    leaf("m.rank0.kda.chunk_prefill", "kda_chunk_prefill"),
                    leaf("m.rank1.sparse_mla.decode", "dsa_sparse_mla_attention"),
                    leaf("m.moe.fused_moe", "nvfp4_fused_moe"),
                ],
                "nodes": [
                    {"Sum": {"children": {"start": 1, "end": 3}}},
                    {"Max": {"overlap": 1.0, "children": {"start": 3, "end": 5}}},
                    {"Leaf": 2},
                    {"Leaf": 0},
                    {"Leaf": 1},
                ],
                "node_labels": [null, null, null, null, null],
            }]})
            .to_string(),
        )
        .unwrap();
        std::fs::write(
            raw.join("run_meta.json"),
            json!({"workers": [{"worker_id": 0, "pool_tag": "main", "gpu_ids": [0, 1]}]})
                .to_string(),
        )
        .unwrap();
        let group = DataType::Struct(
            vec![
                Field::new("prefill_tokens", DataType::UInt32, false),
                Field::new("decode_request_count", DataType::UInt32, false),
            ]
            .into(),
        );
        let cost_log = Schema::new(vec![
            Field::new("pool_tag", DataType::Utf8, false),
            Field::new("worker_id", DataType::UInt16, false),
            Field::new("section", DataType::Utf8, false),
            Field::new("wall_start_ms", DataType::Float64, false),
            Field::new("total_time_ms", DataType::Float64, false),
            Field::new(
                "groups",
                DataType::List(Arc::new(Field::new("item", group, false))),
                false,
            ),
            Field::new(
                "slot_time_ms",
                DataType::List(Arc::new(Field::new("item", DataType::Float32, false))),
                false,
            ),
        ]);
        let row = |start: f64, total: f64, groups: serde_json::Value, slots: [f32; 3]| {
            json!({"pool_tag": "main", "worker_id": 0, "section": "iter", "wall_start_ms": start,
                   "total_time_ms": total, "groups": groups, "slot_time_ms": slots})
        };
        let g = |p: u32, d: u32| json!({"prefill_tokens": p, "decode_request_count": d});
        let ctx = SessionContext::new();
        ctx.register_batch(
            "cost_log",
            batch(
                cost_log,
                &[
                    row(0.0, 7.0, json!([g(10, 0), g(0, 3)]), [6.0, 2.0, 1.0]),
                    row(10.0, 4.0, json!([g(0, 2), g(0, 2)]), [0.0, 3.0, 1.0]),
                    row(60.0, 9.0, json!([g(5, 0), g(5, 0)]), [8.0, 8.0, 1.0]),
                ],
            ),
        )
        .unwrap();
        let state = Schema::new(vec![
            Field::new("logging_time", DataType::Float64, false),
            Field::new("decode_tokens_cum", DataType::UInt64, false),
            Field::new("prefill_tokens_cum", DataType::UInt64, false),
        ]);
        ctx.register_batch(
            "state",
            batch(
                state,
                &[
                    json!({"logging_time": 0.0, "decode_tokens_cum": 0, "prefill_tokens_cum": 0}),
                    json!({"logging_time": 100.0, "decode_tokens_cum": 200, "prefill_tokens_cum": 40}),
                ],
            ),
        )
        .unwrap();

        let (report, payload) = run_phase_breakdown(&ctx, dir.path(), Some((0.0, 50.0)))
            .await
            .unwrap();
        assert_eq!(report["available"], true, "{report}");
        let close = |value: &serde_json::Value, expected: f64| {
            let value = value.as_f64().unwrap();
            assert!((value - expected).abs() < 1e-9, "{value} != {expected}");
        };
        let cluster = &report["cluster"];
        close(&cluster["real_gpu_s"], 0.05 * 2.0);
        close(&cluster["busy_gpu_s"], (7.0 + 4.0) * 2.0 / 1000.0);
        close(&cluster["idle_gpu_s"], 0.1 - 0.022);
        close(&cluster["closure_error_gpu_s"], 0.0);
        let mixed = &cluster["classes"]["mixed"];
        close(&mixed["busy_gpu_s"], 0.014);
        close(&mixed["balanced_gpu_s"], 0.010);
        close(&mixed["imbalance_gpu_s"], 0.004);
        close(&mixed["leaf_phase_gpu_s"]["prefill"], 0.006);
        close(&mixed["leaf_phase_gpu_s"]["decode"], 0.002);
        close(&mixed["leaf_phase_gpu_s"]["shared"], 0.002);
        close(&mixed["kernel_groups_gpu_s"]["kda_chunk_prefill"], 0.006);
        let decode = &cluster["classes"]["decode"];
        close(&decode["busy_gpu_s"], 0.008);
        close(&decode["imbalance_gpu_s"], 0.003);
        close(&cluster["classes"]["prefill"]["busy_gpu_s"], 0.0);
        close(&report["tokens"]["computed_prefill_tokens"], 10.0);
        close(&report["tokens"]["output_tokens"], 100.0);
        close(
            &report["normalized"]["real_per_1m_output_tokens"],
            0.1 / 100.0 * 1e6,
        );
        assert_eq!(payload["pools"][0]["pool_tag"], "main");
        assert!(payload["pools"][0]["classes"]["mixed"]
            .get("top_locations")
            .is_none());
    }

    #[test]
    fn leaf_phase_reads_name_and_kind_tokens() {
        assert_eq!(
            leaf_phase("unified.kda_moe.kda.chunk_prefill", "kda_chunk_prefill"),
            0
        );
        assert_eq!(
            leaf_phase(
                "unified.dsa_moe.dsa.sparse_mla.decode",
                "dsa_sparse_mla_attention"
            ),
            1
        );
        assert_eq!(
            leaf_phase(
                "unified.kda_moe.kda.recoverssm_conv_verify",
                "kda_recoverssm_conv_verify"
            ),
            1
        );
        assert_eq!(
            leaf_phase(
                "unified.kda_recoverssm_commit_group0",
                "kda_recoverssm_commit"
            ),
            1
        );
        assert_eq!(
            leaf_phase("unified.dflash2.layer.ffn.down_proj", "single_gemm"),
            1
        );
        assert_eq!(
            leaf_phase(
                "unified.kda_moe.moe.routed_rank0.fused_moe",
                "nvfp4_fused_moe"
            ),
            2
        );
        assert_eq!(
            leaf_phase(
                "unified.dsa_moe.dsa.glue.short_decode_causal_fill",
                "elementwise"
            ),
            1
        );
    }

    #[test]
    fn kernel_groups_merge_families_and_draft() {
        assert_eq!(
            kernel_group("x.attn_mhc_post_pre", "mhc_fused_post_pre_rms_norm"),
            "mhc_*"
        );
        assert_eq!(
            kernel_group("x.moe.combine", "moe_ep_reduce_scatter"),
            "moe_ep_* exchange"
        );
        assert_eq!(
            kernel_group("unified.dflash2.selector.lm_head", "single_gemm"),
            "draft"
        );
        assert_eq!(
            kernel_group("unified.lm_head", "single_gemm"),
            "single_gemm"
        );
    }

    #[test]
    fn cumulative_counters_interpolate_between_ticks() {
        let samples = [(0.0, 0.0, 0.0), (10.0, 100.0, 50.0), (20.0, 300.0, 50.0)];
        assert_eq!(interpolate(&samples, 15.0, |s| s.1), Some(200.0));
        assert_eq!(interpolate(&samples, 10.0, |s| s.1), Some(100.0));
        assert_eq!(interpolate(&samples, -5.0, |s| s.1), Some(0.0));
        assert_eq!(interpolate(&samples, 25.0, |s| s.2), Some(50.0));
    }
}
