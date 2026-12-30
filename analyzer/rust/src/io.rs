//! Artifact path helpers + JSON writer. The run dir uses the ref layout:
//! `raw/` (sim parquet) · `reports/` (numbers JSON) · `payloads/` (plot JSON) ·
//! `plots/` (Python PNG). The analyzer writes directly into `reports/` /
//! `payloads/`, so no post-hoc file shuffling is needed.

use std::collections::BTreeMap;
use std::fs;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::Value;

/// Version of the report/payload JSON contract shared by every metric. Bump on
/// any breaking change to the envelope shape (`meta`/`metrics`/`series`/…) so the
/// Python renderer can refuse a payload it doesn't understand.
pub const SCHEMA_VERSION: u32 = 1;

const RAW_DIR: &str = "raw";
const REPORTS_DIR: &str = "reports";
const PAYLOADS_DIR: &str = "payloads";
const PLOTS_DIR: &str = "plots";
static JSON_TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Find an input artifact, searching the run root then `raw/`/`reports/`/… (the
/// sim writes parquet under `raw/`; older runs may have them at the root).
pub fn resolve_artifact_path(log_dir: &Path, name: &str) -> PathBuf {
    for sub in ["", RAW_DIR, REPORTS_DIR, PAYLOADS_DIR, PLOTS_DIR] {
        let p = if sub.is_empty() {
            log_dir.join(name)
        } else {
            log_dir.join(sub).join(name)
        };
        if p.exists() {
            return p;
        }
    }
    log_dir.join(RAW_DIR).join(name)
}

/// The run's deployment name (e.g. `"unified"`), read as a bare string from
/// `params.json`. This is the analyzer's only deployment input — it stays a
/// string (no `simulator` dep), mirroring how we read parquet by column name.
/// `None` if the file is absent/unparseable; the applicability gate then keeps
/// only `Applies::All` subjects, which is the safe default for an unknown run.
pub fn read_deployment(log_dir: &Path) -> Option<String> {
    let path = resolve_artifact_path(log_dir, "params.json");
    let text = fs::read_to_string(path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    json.get("deployment")?.as_str().map(str::to_owned)
}

/// The run's GPU facts from `run_meta.json` (sim-written, L7): `(num_gpus,
/// gpu_name)`. Like [`read_deployment`], read as bare JSON (no `simulator` dep).
/// `None` if absent/unparseable; the throughput subject then treats the run as
/// single-GPU (the honest default for a run that predates the sidecar).
pub fn read_run_meta(log_dir: &Path) -> Option<(usize, String)> {
    let path = resolve_artifact_path(log_dir, "run_meta.json");
    let text = fs::read_to_string(path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    let num_gpus = json.get("num_gpus")?.as_u64()? as usize;
    let gpu_name = json
        .get("gpus")
        .and_then(|g| g.get(0))
        .and_then(|g| g.get("name"))
        .and_then(|n| n.as_str())
        .unwrap_or("")
        .to_owned();
    Some((num_gpus, gpu_name))
}

/// Which iterations a run's `cost_log` holds, from `run_meta.json`'s `cost_log`
/// (`io.cost_log_mode`, run_meta v7+). A run without the field logged every
/// iteration, which is the only mode older simulators had.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CostLogCoverage {
    /// Every iteration has its rows.
    Every,
    /// Only iterations whose `iter_id` is a multiple of `iterations` have rows,
    /// each with all of its sections.
    Stride { iterations: u64 },
    /// The run wrote no `cost_log`.
    Off,
}

impl CostLogCoverage {
    /// Logged iterations between two logged iterations: what one logged row
    /// stands for in a run-wide total.
    pub fn every(self) -> u64 {
        match self {
            CostLogCoverage::Stride { iterations } => iterations,
            CostLogCoverage::Every | CostLogCoverage::Off => 1,
        }
    }

    /// [`every`](Self::every) as a multiplier for summed times and work.
    pub fn weight(self) -> f64 {
        self.every() as f64
    }

    /// A subject's own `iter_id % stride` sample, where `stride` was sized in
    /// run iterations (from `MAX(iter_id)`): rounded up to a multiple of the
    /// logged stride so the filter keeps logged iterations only, at about the
    /// same count.
    pub fn align_run_stride(self, stride: u64) -> u64 {
        let every = self.every();
        stride.max(1).div_ceil(every) * every
    }

    /// A subject's own sample sized in *logged* iterations (from a row count):
    /// every `stride`-th logged iteration is `iter_id % (stride × every) = 0`.
    pub fn logged_stride(self, stride: u64) -> u64 {
        stride.max(1) * self.every()
    }

    /// The reason a `cost_log` subject gives when the log is missing.
    pub fn absent_reason(self) -> &'static str {
        match self {
            CostLogCoverage::Off => "cost_log not written: the run set io.cost_log_mode: off",
            _ => "cost_log/ dir not found",
        }
    }

    /// The reason a subject that needs every iteration gives under `stride`.
    pub fn needs_every_iteration_reason(self) -> Option<String> {
        match self {
            CostLogCoverage::Stride { iterations } => Some(format!(
                "cost_log holds 1 in {iterations} iterations (io.cost_log_mode: stride); \
                 this subject needs every iteration — rerun with io.cost_log_mode: full"
            )),
            _ => None,
        }
    }

    /// The caveat a sampled-log report carries, `None` for a complete log.
    pub fn sampling_note(self) -> Option<Value> {
        match self {
            CostLogCoverage::Stride { iterations } => Some(serde_json::json!({
                "mode": "stride",
                "stride_iterations": iterations,
                "caveat": format!(
                    "cost_log holds 1 in {iterations} iterations (io.cost_log_mode: stride); \
                     run-wide times, work, and counts are the logged rows × {iterations}, \
                     an estimate with sampling error; per-iteration views show logged \
                     iterations only"
                ),
            })),
            _ => None,
        }
    }
}

pub fn read_cost_log_coverage(log_dir: &Path) -> CostLogCoverage {
    let path = resolve_artifact_path(log_dir, "run_meta.json");
    let Some(json) = fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
    else {
        return CostLogCoverage::Every;
    };
    cost_log_coverage_from_run_meta(&json)
}

fn cost_log_coverage_from_run_meta(json: &Value) -> CostLogCoverage {
    let Some(cost_log) = json.get("cost_log") else {
        return CostLogCoverage::Every;
    };
    match cost_log.get("mode").and_then(Value::as_str) {
        Some("off") => CostLogCoverage::Off,
        Some("stride") => match cost_log.get("stride_iterations").and_then(Value::as_u64) {
            Some(iterations) if iterations > 1 => CostLogCoverage::Stride { iterations },
            _ => CostLogCoverage::Every,
        },
        _ => CostLogCoverage::Every,
    }
}

/// The GPU facts a *timing prediction* records: `(gpu_count, gpu_name)` from
/// `prediction.meta.json`.
///
/// A prediction never runs the scheduler, so it writes no `run_meta.json` — but
/// it does name the GPU it was costed against, and its single `gpu_count`
/// covers the one worker it folds per pool. Callers that need the run's GPU
/// identity should try [`read_run_meta`] first and fall back here; without the
/// fallback a prediction has no hardware peaks at all, which silently collapses
/// the R5 hardware limit onto R4b and leaves the R6/R7 floors unattributed.
pub fn read_prediction_gpu(log_dir: &Path) -> Option<(usize, String)> {
    let path = resolve_artifact_path(log_dir, "prediction.meta.json");
    let text = fs::read_to_string(path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    let gpu_name = json.get("gpu")?.as_str()?.to_owned();
    let gpu_count = json
        .get("gpu_count")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(1)
        .max(1) as usize;
    Some((gpu_count, gpu_name))
}

/// Deployment-defined request-stage vocabulary from `run_meta.json` (v5+).
/// Stage codes in `request_slo` are intentionally opaque to the analyzer until
/// decoded through this sidecar; keeping that lookup here prevents subjects from
/// hard-coding deployment enums or importing simulator types.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageVocabDoc {
    pub deployment: String,
    pub names: Vec<String>,
}

pub fn read_stage_vocab(log_dir: &Path) -> Option<StageVocabDoc> {
    let path = resolve_artifact_path(log_dir, "run_meta.json");
    let text = fs::read_to_string(path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    stage_vocab_from_run_meta(&json)
}

fn stage_vocab_from_run_meta(json: &serde_json::Value) -> Option<StageVocabDoc> {
    let vocab = json.get("stage_vocab")?;
    let deployment = vocab.get("deployment")?.as_str()?.to_owned();
    let names = vocab
        .get("names")?
        .as_array()?
        .iter()
        .map(|name| name.as_str().map(str::to_owned))
        .collect::<Option<Vec<_>>>()?;
    (!names.is_empty()).then_some(StageVocabDoc { deployment, names })
}

/// Read + parse per-worker cost manifests under `raw/cost_manifest/`.
///
/// Manifest filenames are keyed exactly like cost-log parquet filenames:
/// `worker_<pool_tag>_<worker_id>.json`. `worker_id` is only unique within a
/// pool, so trace consumers must use the `(pool_tag, worker_id)` pair from each
/// cost_log row to select the right CostTree.
pub fn read_cost_manifests(
    log_dir: &Path,
) -> Result<BTreeMap<(String, u16), crate::trace::manifest::ManifestDoc>> {
    use anyhow::{bail, Context};
    let dir = resolve_artifact_path(log_dir, "cost_manifest");
    if !dir.is_dir() {
        bail!("cost_manifest/ dir not found under {}", log_dir.display());
    }

    let mut manifests = BTreeMap::new();
    for entry in fs::read_dir(&dir).with_context(|| format!("read {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) != Some("json") {
            continue;
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .with_context(|| format!("invalid manifest filename {}", path.display()))?;
        let rest = stem.strip_prefix("worker_").with_context(|| {
            format!(
                "manifest filename must start with worker_: {}",
                path.display()
            )
        })?;
        let (pool_tag, worker_id) = rest.rsplit_once('_').with_context(|| {
            format!(
                "manifest filename must end with _<worker_id>: {}",
                path.display()
            )
        })?;
        let worker_id: u16 = worker_id
            .parse()
            .with_context(|| format!("parse worker id from {}", path.display()))?;
        let text = fs::read_to_string(&path)
            .with_context(|| format!("read cost manifest at {}", path.display()))?;
        let manifest =
            serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
        let old = manifests.insert((pool_tag.to_owned(), worker_id), manifest);
        if old.is_some() {
            bail!("duplicate cost manifest key ({pool_tag}, {worker_id})");
        }
    }
    if manifests.is_empty() {
        bail!(
            "cost_manifest/ contains no worker_*.json files under {}",
            log_dir.display()
        );
    }
    Ok(manifests)
}

/// Output path for a Perfetto trace: `<log_dir>/traces/<prefix>.pftrace.gz`.
pub fn trace_path(log_dir: &Path, prefix: &str) -> PathBuf {
    log_dir.join("traces").join(format!("{prefix}.pftrace.gz"))
}

/// The run's `(pool_tag, worker_id) → numeric pool` rows from `run_meta.json`
/// (sim-written, L7). `worker_id` is only unique within a pool, so dropping the
/// tag would alias workers such as AFD `attn/0` and `ffn/0`.
///
/// Every worker carries an authoritative `pool_tag` in `workers[]` (run_meta v4+,
/// stamped per GPU at `GpuCluster::allocate`), so the role tag is read directly —
/// no `comm_groups` reverse-recovery. Read as bare JSON (no `simulator` dep), like
/// [`read_run_meta`]. `None` means the sidecar lacks a usable tagged roster (absent
/// file, or a pre-v4 log whose non-KV workers still have a null tag); the
/// utilization subject then derives its roster from the observed composite keys in
/// `cost_log`.
pub fn read_worker_pools(log_dir: &Path) -> Option<Vec<(String, u64, u64)>> {
    let path = resolve_artifact_path(log_dir, "run_meta.json");
    let text = fs::read_to_string(path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    worker_pools_from_run_meta(&json)
}

fn worker_pools_from_run_meta(json: &serde_json::Value) -> Option<Vec<(String, u64, u64)>> {
    let workers = json.get("workers")?.as_array()?;
    let worker_pool_rows: Vec<(String, u64, u64)> = workers
        .iter()
        .filter_map(|worker| {
            let worker_id = worker.get("worker_id")?.as_u64()?;
            let pool = worker.get("pool")?.as_u64()?;
            let pool_tag = worker.get("pool_tag").and_then(Value::as_str)?.to_owned();
            Some((pool_tag, worker_id, pool))
        })
        .collect();
    (!worker_pool_rows.is_empty()).then_some(worker_pool_rows)
}

/// Per-worker × group KV-pool capacities from `run_meta.json`'s `workers[]`
/// (v3+), as `(pool_tag, worker_id, group_id, capacity)`, in the KV units the
/// `kv_snapshot` series counts: `capacity_units` from v6, `capacity_tokens`
/// before (those runs counted tokens). This is the static
/// denominator the `kv-occupancy` subject divides the `kv_snapshot` series by; the
/// `pool_tag` matches the snapshot rows' key exactly (worker_id alone collides
/// across pools). Read as bare JSON (no `simulator` dep), like [`read_worker_pools`].
/// `None` when the sidecar is absent/unparseable or carries no KV worker (a run
/// with KV logging off, or a deployment with no KV pool) — the subject then reports
/// raw token occupancy without a capacity reference.
pub fn read_kv_capacities(log_dir: &Path) -> Option<Vec<(String, u64, u64, u64)>> {
    let path = resolve_artifact_path(log_dir, "run_meta.json");
    let text = fs::read_to_string(path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    let workers = json.get("workers")?.as_array()?;
    let mut out = Vec::new();
    for w in workers {
        // Every worker carries a `pool_tag` (v4+); a non-KV worker (AFD ffn) simply
        // has an empty `kv_pools`, so the inner loop emits nothing for it.
        let Some(tag) = w.get("pool_tag").and_then(|t| t.as_str()) else {
            continue;
        };
        let worker_id = w.get("worker_id").and_then(|v| v.as_u64()).unwrap_or(0);
        let Some(pools) = w.get("kv_pools").and_then(|p| p.as_array()) else {
            continue;
        };
        for p in pools {
            let group_id = p.get("group_id").and_then(|v| v.as_u64()).unwrap_or(0);
            let capacity = p
                .get("capacity_units")
                .or_else(|| p.get("capacity_tokens"))
                .and_then(|v| v.as_u64())
                .unwrap_or(0);
            out.push((tag.to_owned(), worker_id, group_id, capacity));
        }
    }
    (!out.is_empty()).then_some(out)
}

/// Per-worker physical GPU counts from `run_meta.json`'s `workers[]`, keyed by
/// the `(pool_tag, worker_id)` composite the cost_log rows and cost manifests use
/// — `(pool_tag, worker_id, gpu_ids.len())`.
///
/// `G_worker` MUST be read here, never inferred from tp×dp×ep degrees: whether a
/// "tp4+dp8" pool is one 32-GPU worker or eight 4-GPU workers is a deployment
/// definition, and it is what the `optimality` subject multiplies busy/held wall
/// time by to get GPU·seconds. Every worker carries an authoritative `pool_tag`
/// (run_meta v4+), so the role tag is read directly — no `comm_groups` recovery.
/// `None` when the sidecar is absent/unparseable or carries no worker roster (or a
/// pre-v4 log whose non-KV workers still have a null tag); the subject then degrades
/// to a single aggregate GPU.
pub fn read_worker_gpu_counts(log_dir: &Path) -> Option<Vec<(String, u16, usize)>> {
    let path = resolve_artifact_path(log_dir, "run_meta.json");
    let text = fs::read_to_string(path).ok()?;
    let json: serde_json::Value = serde_json::from_str(&text).ok()?;
    let workers = json.get("workers")?.as_array()?;
    let rows: Vec<(String, u16, usize)> = workers
        .iter()
        .filter_map(|worker| {
            let worker_id = worker.get("worker_id")?.as_u64()?;
            let pool_tag = worker.get("pool_tag").and_then(Value::as_str)?.to_owned();
            let gpus = worker.get("gpu_ids").and_then(Value::as_array)?.len();
            Some((pool_tag, worker_id as u16, gpus))
        })
        .collect();
    (!rows.is_empty()).then_some(rows)
}

/// Physical GPU count of each worker the caller folds, from whichever producer
/// wrote the run: a simulation's `run_meta.json` roster, else a timing
/// prediction's single `prediction.meta.json` `gpu_count` (a prediction folds one
/// worker per pool, so that count describes every worker its manifests name).
/// `None` when neither sidecar names a GPU count.
pub fn resolve_worker_gpu_counts<'a>(
    log_dir: &Path,
    workers: impl IntoIterator<Item = &'a (String, u16)>,
) -> Option<Vec<(String, u16, usize)>> {
    read_worker_gpu_counts(log_dir).or_else(|| {
        let (gpu_count, _) = read_prediction_gpu(log_dir)?;
        Some(
            workers
                .into_iter()
                .map(|(pool_tag, worker_id)| (pool_tag.clone(), *worker_id, gpu_count))
                .collect(),
        )
    })
}

pub fn report_path(log_dir: &Path, name: &str) -> PathBuf {
    log_dir.join(REPORTS_DIR).join(name)
}

pub fn payload_path(log_dir: &Path, name: &str) -> PathBuf {
    log_dir.join(PAYLOADS_DIR).join(name)
}

pub fn write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let parent = path
        .parent()
        .with_context(|| format!("JSON output path has no parent: {}", path.display()))?;
    fs::create_dir_all(parent)?;
    let bytes = serde_json::to_vec_pretty(value)?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .with_context(|| format!("invalid JSON output filename: {}", path.display()))?;
    let (temp_path, mut file) = loop {
        let sequence = JSON_TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(
            ".{file_name}.{}.{}.tmp",
            std::process::id(),
            sequence
        ));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => break (candidate, file),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(error).with_context(|| format!("create {}", candidate.display()))
            }
        }
    };
    let publish = (|| -> Result<()> {
        file.write_all(&bytes)
            .with_context(|| format!("write {}", temp_path.display()))?;
        file.sync_all()
            .with_context(|| format!("sync {}", temp_path.display()))?;
        drop(file);
        fs::rename(&temp_path, path)
            .with_context(|| format!("publish {} as {}", temp_path.display(), path.display()))?;
        Ok(())
    })();
    if let Err(error) = publish {
        let _ = fs::remove_file(&temp_path);
        return Err(error);
    }
    println!("wrote {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn cost_log_coverage_reads_run_meta_and_aligns_strides() {
        assert_eq!(
            cost_log_coverage_from_run_meta(&json!({})),
            CostLogCoverage::Every
        );
        assert_eq!(
            cost_log_coverage_from_run_meta(&json!({"cost_log": {"mode": "full"}})),
            CostLogCoverage::Every
        );
        assert_eq!(
            cost_log_coverage_from_run_meta(&json!({"cost_log": {"mode": "off"}})),
            CostLogCoverage::Off
        );
        let stride = cost_log_coverage_from_run_meta(
            &json!({"cost_log": {"mode": "stride", "stride_iterations": 16}}),
        );
        assert_eq!(stride, CostLogCoverage::Stride { iterations: 16 });
        assert_eq!(stride.weight(), 16.0);
        assert_eq!(stride.align_run_stride(1), 16);
        assert_eq!(stride.align_run_stride(50), 64);
        assert_eq!(stride.logged_stride(3), 48);
        assert!(stride.sampling_note().is_some());
        assert!(stride.needs_every_iteration_reason().is_some());
        assert_eq!(CostLogCoverage::Every.align_run_stride(50), 50);
        assert_eq!(CostLogCoverage::Every.logged_stride(3), 3);
        assert!(CostLogCoverage::Every.sampling_note().is_none());
    }

    #[test]
    fn json_publication_atomically_replaces_the_previous_document() {
        let log_dir = tempfile::tempdir().expect("temp log dir");
        let path = log_dir.path().join("payloads").join("index.json");

        write_json(&path, &json!({"generation": "old"})).unwrap();
        write_json(&path, &json!({"generation": "new", "rows": [1, 2]})).unwrap();

        let value: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert_eq!(value, json!({"generation": "new", "rows": [1, 2]}));
        let names: Vec<_> = fs::read_dir(path.parent().unwrap())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .collect();
        assert_eq!(names, [path.file_name().unwrap()]);
    }

    /// A timing prediction carries the GPU identity the batch optimality subject
    /// needs, and a run directory must not be mistaken for one.
    #[test]
    fn prediction_gpu_is_read_only_from_a_prediction_directory() {
        let log_dir = tempfile::tempdir().expect("temp log dir");
        assert_eq!(read_prediction_gpu(log_dir.path()), None);

        fs::write(
            log_dir.path().join("prediction.meta.json"),
            json!({"gpu": "NVIDIA H200", "gpu_count": 4, "selector": "iter"}).to_string(),
        )
        .expect("write prediction meta");
        assert_eq!(
            read_prediction_gpu(log_dir.path()),
            Some((4, "NVIDIA H200".to_string()))
        );
    }

    #[test]
    fn stage_vocab_parser_preserves_open_category_names() {
        let doc = stage_vocab_from_run_meta(&json!({
            "stage_vocab": {
                "deployment": "future",
                "names": ["pending:prefill", "suspended:preempted", "done:request"]
            }
        }))
        .unwrap();

        assert_eq!(doc.deployment, "future");
        assert_eq!(
            doc.names,
            vec!["pending:prefill", "suspended:preempted", "done:request"]
        );
    }
}
