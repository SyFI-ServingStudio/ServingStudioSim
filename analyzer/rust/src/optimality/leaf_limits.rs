//! `kernel-limits` subject — every logged leaf's distance to its limits.
//!
//! For each `cost_log` row and each slot of that row's CostTree section, the
//! predicted time, the work the leaf logged (FLOPs, local HBM bytes, or network
//! bytes for a communication leaf), and the time that work takes at each rate
//! reference: sustained (R4a), burst = best measured (R4b), hardware (R5). Both
//! batch policies are emitted: `locked` classifies the leaf at its current
//! arithmetic intensity, `unlocked` uses the class R3 chose from the config's
//! large-grid peaks and adds its per-config-best time. Every value comes from
//! [`fold::leaf_limits`], the substitution the optimality ladders fold, so a
//! leaf's limits here sum (through the tree) to the ladder's rungs.
//!
//! The payload is per row and per slot, so it is bounded to small row counts
//! (timing predictions hold one row per case and section); a simulation run is
//! answered by the `optimality` subject instead.

use std::path::Path;

use anyhow::{bail, Context, Result};
use datafusion::prelude::SessionContext;
use serde_json::{json, Value};

use crate::io::{read_cost_manifests, read_prediction_gpu, read_run_meta, SCHEMA_VERSION};
use crate::kernel_query::owning_repo_root;
use crate::session::{
    col, collect, register_cost_log, require_columns, value_f32_list, value_f64, value_string,
    COST_LOG_TABLE,
};

use super::compute_dtype::ComputeDtypeFields;
use super::fold::{self, LeafLimits};
use super::spec::{self, GpuSpec};
use super::{achievable, grid_peaks, prepare};

/// Rows above this are a simulation run, not a prediction: one entry per row and
/// slot would grow with the run, and the optimality subject already folds it.
const MAX_ROWS: usize = 1_024;

const COLUMNS: &[&str] = &[
    "pool_tag",
    "worker_id",
    "iter_id",
    "section",
    "layer",
    "slot_time_ms",
    "slot_flops",
    "slot_bytes",
];

pub async fn run_kernel_limits(ctx: &SessionContext, log_dir: &Path) -> Result<(Value, Value)> {
    if !register_cost_log(ctx, log_dir).await? {
        let reason = crate::io::read_cost_log_coverage(log_dir).absent_reason();
        return Ok(unavailable(log_dir, reason));
    }
    require_columns(ctx, COST_LOG_TABLE, COLUMNS).await?;
    let count_batches = collect(ctx, "SELECT COUNT(*) AS rows FROM cost_log").await?;
    let rows = count_batches
        .first()
        .map(|batch| value_f64(col(batch, "rows")?, 0))
        .transpose()?
        .unwrap_or(0.0) as usize;
    if rows > MAX_ROWS {
        let reason = format!(
            "cost_log holds {rows} rows (> {MAX_ROWS}); per-row leaf limits are for timing \
             predictions, and a run's limits are folded by the optimality subject"
        );
        return Ok(unavailable(log_dir, &reason));
    }
    let manifests = match read_cost_manifests(log_dir) {
        Ok(manifests) => manifests,
        Err(error) => {
            let reason = format!("cost_manifest/ unreadable ({error:#})");
            return Ok(unavailable(log_dir, &reason));
        }
    };

    let (_, gpu_name) = read_run_meta(log_dir)
        .or_else(|| read_prediction_gpu(log_dir))
        .unwrap_or((1, String::new()));
    let repository_root = owning_repo_root(log_dir).ok();
    let mut caveats: Vec<String> = Vec::new();
    let (gpu_spec_matched, gpu_spec) = match repository_root
        .as_deref()
        .and_then(|root| spec::load_gpu_spec(root, &gpu_name))
    {
        Some((name, spec)) => (Some(name), spec),
        None => {
            caveats.push(format!(
                "no gpu/spec.json entry for gpu_name {gpu_name:?}: hardware limits equal burst"
            ));
            (None, GpuSpec::default())
        }
    };
    let grid_peak_catalog = grid_peaks::load_or_generate(log_dir, &manifests);
    if grid_peak_catalog.is_empty() {
        caveats.push(format!(
            "grid peaks {}: unlocked per-config best equals the predicted time and \
             communication burst limits equal it too",
            grid_peak_catalog.source
        ));
    }
    let achievable_peaks = achievable::load_or_generate(log_dir, &gpu_name);
    if achievable_peaks.is_empty() {
        caveats.push(format!(
            "achievable peaks {}: local burst limits equal sustained",
            achievable_peaks.source
        ));
    }
    caveats.extend(prepare::cross_node_communication_caveat(manifests.values()));
    let compute_dtypes = ComputeDtypeFields::for_repo(repository_root.as_deref());
    let (_, plans) = prepare::build_section_fold_plans(
        &manifests,
        &grid_peak_catalog,
        &achievable_peaks,
        &gpu_spec,
        &compute_dtypes,
    );

    let imbalance = fold::routing_imbalance_projection(ctx).await?;
    let batches = collect(
        ctx,
        &format!(
            "SELECT CAST(pool_tag AS VARCHAR) AS pool_tag, CAST(worker_id AS BIGINT) AS worker_id, \
             CAST(iter_id AS BIGINT) AS iter_id, CAST(section AS VARCHAR) AS section, \
             CAST(layer AS BIGINT) AS layer, slot_time_ms, slot_flops, slot_bytes{imbalance} \
             FROM cost_log ORDER BY pool_tag, worker_id, iter_id, section, layer"
        ),
    )
    .await?;
    let mut entries = Vec::with_capacity(rows);
    for batch in &batches {
        for row in 0..batch.num_rows() {
            let pool_tag = value_string(col(batch, "pool_tag")?, row)?;
            let worker_id = value_f64(col(batch, "worker_id")?, row)?;
            if !(0.0..=f64::from(u16::MAX)).contains(&worker_id) || worker_id.fract() != 0.0 {
                bail!("cost_log worker_id is not a u16 integer at row {row}");
            }
            let worker_id = worker_id as u16;
            let section = value_string(col(batch, "section")?, row)?;
            let key = (pool_tag.clone(), worker_id, section.clone());
            let plan = plans
                .get(&key)
                .with_context(|| format!("no CostTree manifest section for row {key:?}"))?;
            let times = value_f32_list(col(batch, "slot_time_ms")?, row)?;
            let flops = value_f32_list(col(batch, "slot_flops")?, row)?;
            let bytes = value_f32_list(col(batch, "slot_bytes")?, row)?;
            // Empty for a row in which no leaf reports routing imbalance.
            let imbalance = match batch.column_by_name(fold::ROUTING_IMBALANCE_COLUMN) {
                Some(column) => value_f32_list(column, row)?,
                None => Vec::new(),
            };
            let slots = plan.manifest.slots.len();
            if times.len() != slots
                || flops.len() != slots
                || bytes.len() != slots
                || !(imbalance.is_empty() || imbalance.len() == slots)
            {
                bail!("cost_log row {key:?} does not match its manifest's {slots} slots");
            }
            let limits = |lock_batch_size: bool| -> Vec<LeafLimits> {
                (0..slots)
                    .map(|slot| {
                        fold::leaf_limits(
                            plan,
                            slot,
                            fold::balanced_time_ms(
                                times[slot],
                                imbalance.get(slot).copied().unwrap_or(0.0),
                            ),
                            flops[slot],
                            bytes[slot],
                            gpu_spec.mem_bandwidth_gbps,
                            lock_batch_size,
                        )
                    })
                    .collect()
            };
            let locked = limits(true);
            let column = |value: fn(&LeafLimits) -> f64| -> Vec<Value> {
                locked.iter().map(|limit| rounded(value(limit))).collect()
            };
            let mut entry = json!({
                "pool_tag": pool_tag,
                "worker_id": worker_id,
                "iter_id": value_f64(col(batch, "iter_id")?, row)? as i64,
                "section": section,
                "layer": value_f64(col(batch, "layer")?, row)? as i64,
                "ms": times.iter().copied().map(rounded).collect::<Vec<_>>(),
                "flops": flops.iter().copied().map(rounded).collect::<Vec<_>>(),
                "local_bytes": column(|limit| limit.local_bytes),
                "network_bytes": column(|limit| limit.network_bytes),
                "locked": mode_json(&locked, false),
                "unlocked": mode_json(&limits(false), true),
            });
            if !imbalance.is_empty() {
                // `ms` stays the logged time; the limits start from it minus this.
                entry["routing_imbalance_ms"] =
                    json!(imbalance.iter().copied().map(rounded).collect::<Vec<_>>());
            }
            entries.push(entry);
        }
    }

    let meta = json!({
        "log_dir": log_dir.display().to_string(),
        "gpu_name": gpu_name,
        "gpu_spec_matched": gpu_spec_matched,
        "grid_peaks_source": grid_peak_catalog.source,
        "achievable_peaks_source": achievable_peaks.source,
        "caveats": caveats,
    });
    let report = json!({
        "schema_version": SCHEMA_VERSION,
        "available": true,
        "meta": meta,
        "rows": entries.len(),
        "definitions": definitions(),
    });
    let payload = json!({
        "schema_version": SCHEMA_VERSION,
        "available": true,
        "meta": meta,
        "rows": entries,
        "definitions": definitions(),
    });
    Ok((report, payload))
}

/// One batch policy's per-slot columns.
fn mode_json(limits: &[LeafLimits], per_config_best: bool) -> Value {
    let column = |value: fn(&LeafLimits) -> f64| -> Vec<Value> {
        limits.iter().map(|limit| rounded(value(limit))).collect()
    };
    let mut value = json!({
        "bound": limits.iter().map(|limit| limit.bound.wire_name()).collect::<Vec<_>>(),
        "sustained_ms": column(|limit| limit.sustained_ms),
        "burst_ms": column(|limit| limit.achievable_ms),
        "hardware_ms": column(|limit| limit.hardware_ms),
    });
    if per_config_best {
        value["per_config_best_ms"] = json!(column(|limit| limit.per_config_best_ms));
    }
    value
}

/// Four significant digits: the payload is read by people and charts, and the
/// simulator's own times are f32.
fn rounded(value: f64) -> Value {
    if value == 0.0 || !value.is_finite() {
        return json!(0.0);
    }
    let scale = 10f64.powi(3 - value.abs().log10().floor() as i32);
    json!((value * scale).round() / scale)
}

fn definitions() -> Value {
    json!({
        "rows": "one per cost_log row: (pool_tag, worker_id, iter_id = prediction case, section, layer); every array is indexed by the section's manifest slot",
        "ms": "the predicted time of one call of the leaf (Scale ancestors repeat it)",
        "flops": "FLOPs the leaf's kernel logged",
        "local_bytes": "HBM bytes a local leaf logged (0 for a communication leaf)",
        "network_bytes": "bytes the leaf moves per GPU over the interconnect: a communication leaf's logged bytes (bus bandwidth x time); for a local leaf whose kind fuses communication into compute (KernelDoc.fuses_communication), its FLOPs (HBM bytes for a fused kind without FLOPs) x its config's network bytes per FLOP (per HBM byte); 0 for every other local leaf",
        "bound": "compute | memory | network: the resource the hardware limit divides by; locked classifies the leaf's current FLOPs/byte against the GPU ridge, unlocked uses the class R3 chose from the config's large-grid peaks; a fused leaf reads network when its network bytes at the one-way interconnect outlast its local work",
        "per_config_best_ms": "unlocked only: the work at the config's best grid rate (R3)",
        "sustained_ms": "R4a: compute at the sustained back-to-back GEMM rate of its dtype class, memory at the sustained large-copy rate (gpu/spec.json sustained); network at the burst rate (no sustained link rate is measured)",
        "burst_ms": "R4b: compute at the best measured single_gemm of its dtype class, memory at the best >= 1 GiB copy, network at the best grid bus bandwidth among the configs of the kind in this run's manifests",
        "hardware_ms": "R5: compute or memory at the gpu/spec.json peak, network at the one-way interconnect (half the bidirectional interconnect_bandwidth_gbps); a cross-node communication leaf (p2p_inter, NIC fabrics) at its burst rate, since gpu/spec.json has no inter-node bandwidth",
        "fused": "a leaf whose kind fuses communication into compute is a local leaf: every limit is its FLOPs or HBM bytes at that rate, but never below network_bytes at the one-way interconnect (limit = max(local limit, network_bytes / link)), capped by the limit above",
        "monotone": "each limit is capped at the one above it: ms >= per_config_best_ms >= sustained_ms >= burst_ms >= hardware_ms (locked: ms >= sustained_ms)",
    })
}

fn unavailable(log_dir: &Path, reason: &str) -> (Value, Value) {
    let body = json!({
        "schema_version": SCHEMA_VERSION,
        "available": false,
        "meta": {"log_dir": log_dir.display().to_string(), "reason": reason},
    });
    (body.clone(), body)
}

#[cfg(test)]
mod tests {
    use super::rounded;

    #[test]
    fn values_keep_four_significant_digits() {
        assert_eq!(rounded(0.123456), 0.1235);
        assert_eq!(rounded(98_765.4), 98_770.0);
        assert_eq!(rounded(1.2e12), 1.2e12);
        assert_eq!(rounded(0.0), 0.0);
        assert_eq!(rounded(f64::NAN), 0.0);
    }
}
