//! Fold algorithm — the ladder's compute core, fed by [`super::prepare`].
//!
//! R0/R1 are exact SQL sums over every row ([`read_exact_worker_totals`]). R2..R5 fold
//! a stride-sampled set of rows ([`accumulate_fold`]): each rung substitutes its
//! leaf values and re-evaluates the section's tree with [`Attribution`] (rank
//! `Max` → mean, stream `Parallel` → max), one tree walk per row for all six
//! rungs (R2, R3, R4a, R4b, R5). Unlocked analysis selects one grid throughput
//! basis for R3 and reuses it for R4a, R4b and R5. Locked-batch analysis sets R3=R2 and selects R5's
//! basis from each current leaf. The sampled sums land in each worker's
//! accumulators and, per slot, in `(location, worker)` attribution cells.
//!
//! A leaf that logs `slot_routing_imbalance_ms` (a fused EP MoE call, whose time
//! is its busiest rank's) enters every rung at its balanced time, `slot_time_ms`
//! minus that imbalance, with its logged (balanced) FLOPs and bytes. The rows
//! that carry any are folded once more at observed times, and the difference is
//! the routing share of `R1 - R2` ([`WorkerFoldAccumulator::sampled_routing_imbalance_ms`],
//! [`LocationFold::routing_imbalance_ms`]).

use std::collections::HashMap;

use anyhow::{anyhow, Result};
use arrow_array::{Array, Float32Array, ListArray, RecordBatch, StringArray};
use datafusion::prelude::SessionContext;

use crate::session::{col, collect, value_f64};
use crate::trace::manifest::{Attribution, RankFold, TieBreak};

use super::prepare::SectionFoldPlan;
use super::{FOLD_RUNGS, MAX_STRIDE, TARGET_SAMPLED_ITERS};

/// A routed-expert leaf's necessary work: its local R5 time, split by the
/// resource it divides by. Nothing inside a routed-expert call is unnecessary
/// (which experts a batch touches is the router's, not the kernel's), so this is
/// the leaf's R5 contribution in the mode at hand, without the network floor of
/// a kind that fuses dispatch/combine into the call (that stays communication).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct RoutedWork {
    pub(crate) compute: f64,
    pub(crate) memory: f64,
}

impl RoutedWork {
    pub(crate) fn total(self) -> f64 {
        self.compute + self.memory
    }

    pub(crate) fn scaled(self, factor: f64) -> Self {
        Self {
            compute: self.compute * factor,
            memory: self.memory * factor,
        }
    }

    pub(crate) fn add_assign(&mut self, other: Self) {
        self.compute += other.compute;
        self.memory += other.memory;
    }
}

/// One `(location, worker)` cell of the sampled fold, in GPU·ms before anchoring.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct LocationFold {
    /// `[R2, R3, R4a, R4b, R5]`.
    pub(super) rungs_ms: [f64; FOLD_RUNGS],
    /// The routed-expert share of R5 ([`RoutedWork`]); zero for other leaves.
    pub(super) routed_ms: RoutedWork,
    /// Observed-time contribution minus balanced R2 contribution: this
    /// location's share of the routing imbalance (zero without one).
    pub(super) routing_imbalance_ms: f64,
}

/// Per-worker exact totals + sampled fold accumulators.
pub(super) struct WorkerFoldAccumulator {
    pub(super) pool_tag: String,
    pub(super) worker_id: u16,
    pub(super) gpu_count: f64,
    /// Exact `Σ total_time_ms` and wall span (ms) over ALL rows.
    pub(super) busy_ms: f64,
    pub(super) span_ms: f64,
    /// Sampled `Σ total_time_ms` and the sampled mean-fold sums for
    /// `[R2, R3, R4a, R4b, R5]` (ms).
    pub(super) sampled_busy_ms: f64,
    pub(super) sampled_rungs_ms: [f64; FOLD_RUNGS],
    /// Sampled fold at observed leaf times minus the sampled R2: the part of
    /// `R1 - R2` that is routed-expert imbalance inside fused leaves (ms).
    pub(super) sampled_routing_imbalance_ms: f64,
}

/// Exact per-worker `Σ total_time_ms` and wall span from ALL rows (cheap SQL).
pub(super) async fn read_exact_worker_totals(
    ctx: &SessionContext,
    gpu_count_by_worker: &HashMap<(String, u16), f64>,
) -> Result<Vec<WorkerFoldAccumulator>> {
    let record_batches = collect(
        ctx,
        "SELECT CAST(pool_tag AS VARCHAR) AS pool_tag, worker_id, \
                SUM(total_time_ms) AS busy, \
                MIN(wall_start_ms) AS w0, \
                MAX(wall_start_ms + total_time_ms) AS w1 \
         FROM cost_log GROUP BY pool_tag, worker_id",
    )
    .await?;
    let mut worker_accumulators = Vec::new();
    for batch in &record_batches {
        let pool_tags = string_column(batch, "pool_tag")?;
        let worker_ids = col(batch, "worker_id")?;
        let busy_times = col(batch, "busy")?;
        let wall_starts = col(batch, "w0")?;
        let wall_ends = col(batch, "w1")?;
        for row in 0..batch.num_rows() {
            let pool_tag = pool_tags.value(row).to_string();
            let worker_id = value_f64(worker_ids, row)? as u16;
            let gpu_count = gpu_count_by_worker
                .get(&(pool_tag.clone(), worker_id))
                .copied()
                .unwrap_or(1.0);
            let busy_ms = value_f64(busy_times, row)?.max(0.0);
            let span_ms = (value_f64(wall_ends, row)? - value_f64(wall_starts, row)?).max(0.0);
            worker_accumulators.push(WorkerFoldAccumulator {
                pool_tag,
                worker_id,
                gpu_count,
                busy_ms,
                span_ms,
                sampled_busy_ms: 0.0,
                sampled_rungs_ms: [0.0; FOLD_RUNGS],
                sampled_routing_imbalance_ms: 0.0,
            });
        }
    }
    Ok(worker_accumulators)
}

/// Exact totals for one selected worker iteration. An iteration has no scheduler
/// holding-span boundary of its own, so `span_ms == busy_ms` and therefore R0=R1.
pub(super) async fn read_exact_iteration_total(
    ctx: &SessionContext,
    pool_tag: &str,
    worker_id: u16,
    iter_id: u64,
    gpu_count: f64,
) -> Result<Option<WorkerFoldAccumulator>> {
    let sql_pool_tag = sql_string_literal(pool_tag);
    let record_batches = collect(
        ctx,
        &format!(
            "SELECT COUNT(*) AS n, SUM(total_time_ms) AS busy \
             FROM cost_log WHERE CAST(pool_tag AS VARCHAR) = '{sql_pool_tag}' \
             AND worker_id = {worker_id} AND iter_id = {iter_id}"
        ),
    )
    .await?;
    let Some(batch) = record_batches.first() else {
        return Ok(None);
    };
    if batch.num_rows() == 0 || value_f64(col(batch, "n")?, 0)? <= 0.0 {
        return Ok(None);
    }
    let busy_ms = value_f64(col(batch, "busy")?, 0)?.max(0.0);
    Ok(Some(WorkerFoldAccumulator {
        pool_tag: pool_tag.to_string(),
        worker_id,
        gpu_count,
        busy_ms,
        span_ms: busy_ms,
        sampled_busy_ms: 0.0,
        sampled_rungs_ms: [0.0; FOLD_RUNGS],
        sampled_routing_imbalance_ms: 0.0,
    }))
}

/// Pick the iteration stride: `num_iters / TARGET`, clamped `[1, MAX_STRIDE]`.
pub(super) async fn choose_stride(ctx: &SessionContext) -> Result<u64> {
    let record_batches = collect(
        ctx,
        "SELECT CAST(COALESCE(MAX(iter_id), 0) AS BIGINT) AS mx FROM cost_log",
    )
    .await?;
    let mut num_iters = 1u64;
    if let Some(first_batch) = record_batches.first() {
        if first_batch.num_rows() > 0 {
            let max_iter_id = value_f64(col(first_batch, "mx")?, 0)?;
            if max_iter_id.is_finite() {
                num_iters = max_iter_id as u64 + 1;
            }
        }
    }
    Ok((num_iters / TARGET_SAMPLED_ITERS).clamp(1, MAX_STRIDE))
}

/// Fold the stride-sampled rows: per row the balanced R2..R5 tree values into its
/// worker, and their per-leaf attribution into `(location, worker)`.
pub(super) async fn accumulate_fold(
    ctx: &SessionContext,
    stride: u64,
    hardware_bandwidth_gbps: f64,
    lock_batch_size: bool,
    section_fold_plan_by_key: &HashMap<(String, u16, String), SectionFoldPlan>,
    worker_index_by_key: &HashMap<(String, u16), usize>,
    workers: &mut [WorkerFoldAccumulator],
    sampled_rungs_by_location_worker: &mut HashMap<(u32, usize), LocationFold>,
) -> Result<u64> {
    let imbalance = routing_imbalance_projection(ctx).await?;
    let sql = format!(
        "SELECT CAST(pool_tag AS VARCHAR) AS pool_tag, worker_id, \
                CAST(section AS VARCHAR) AS section, total_time_ms, \
                slot_time_ms, slot_flops, slot_bytes{imbalance} \
         FROM cost_log WHERE iter_id % {stride} = 0"
    );
    accumulate_fold_query(
        ctx,
        &sql,
        hardware_bandwidth_gbps,
        lock_batch_size,
        section_fold_plan_by_key,
        worker_index_by_key,
        workers,
        sampled_rungs_by_location_worker,
    )
    .await
}

/// Exact R2..R5 fold for one selected iteration. Unlike the run aggregate this
/// reads every matching row, so its anchor is exactly the worker's GPU count.
pub(super) async fn accumulate_iteration_fold(
    ctx: &SessionContext,
    pool_tag: &str,
    worker_id: u16,
    iter_id: u64,
    hardware_bandwidth_gbps: f64,
    lock_batch_size: bool,
    section_fold_plan_by_key: &HashMap<(String, u16, String), SectionFoldPlan>,
    worker_index_by_key: &HashMap<(String, u16), usize>,
    workers: &mut [WorkerFoldAccumulator],
    sampled_rungs_by_location_worker: &mut HashMap<(u32, usize), LocationFold>,
) -> Result<u64> {
    let pool_tag = sql_string_literal(pool_tag);
    let imbalance = routing_imbalance_projection(ctx).await?;
    let sql = format!(
        "SELECT CAST(pool_tag AS VARCHAR) AS pool_tag, worker_id, \
                CAST(section AS VARCHAR) AS section, total_time_ms, \
                slot_time_ms, slot_flops, slot_bytes{imbalance} \
         FROM cost_log WHERE CAST(pool_tag AS VARCHAR) = '{pool_tag}' \
         AND worker_id = {worker_id} AND iter_id = {iter_id}"
    );
    accumulate_fold_query(
        ctx,
        &sql,
        hardware_bandwidth_gbps,
        lock_batch_size,
        section_fold_plan_by_key,
        worker_index_by_key,
        workers,
        sampled_rungs_by_location_worker,
    )
    .await
}

async fn accumulate_fold_query(
    ctx: &SessionContext,
    sql: &str,
    hardware_bandwidth_gbps: f64,
    lock_batch_size: bool,
    section_fold_plan_by_key: &HashMap<(String, u16, String), SectionFoldPlan>,
    worker_index_by_key: &HashMap<(String, u16), usize>,
    workers: &mut [WorkerFoldAccumulator],
    sampled_rungs_by_location_worker: &mut HashMap<(u32, usize), LocationFold>,
) -> Result<u64> {
    let record_batches = collect(ctx, &sql).await?;
    let mut sampled_rows = 0u64;
    let mut balanced_fold = Attribution::<FOLD_RUNGS>::default();
    let mut observed_fold = Attribution::<1>::default();
    let mut leaf_rungs_by_slot: Vec<[f64; FOLD_RUNGS]> = Vec::new();
    let mut observed_ms_by_slot: Vec<[f64; 1]> = Vec::new();
    // Per routed-expert slot: the local share of its R5, and its resource.
    let mut routed_share_by_slot: Vec<Option<(f64, bool)>> = Vec::new();
    for batch in &record_batches {
        let pool_tags = string_column(batch, "pool_tag")?;
        let worker_ids = col(batch, "worker_id")?;
        let sections = string_column(batch, "section")?;
        let total_times = col(batch, "total_time_ms")?;
        let (offsets, times) = list_f32_column(batch, "slot_time_ms")?;
        let (_, flops) = list_f32_column(batch, "slot_flops")?;
        let (_, bytes) = list_f32_column(batch, "slot_bytes")?;
        let imbalances = optional_list_f32_column(batch, ROUTING_IMBALANCE_COLUMN)?;
        // Cache the resolved (meta, worker index) across the run of rows sharing
        // one (pool, worker, section) — cost_log is worker/iter ordered.
        let mut cached_plan: Option<((String, u16, String), (&SectionFoldPlan, usize))> = None;
        for row in 0..batch.num_rows() {
            let pool_tag = pool_tags.value(row);
            let worker_id = value_f64(worker_ids, row)? as u16;
            let section = sections.value(row);
            let resolved_plan = match &cached_plan {
                Some((cached_key, cached_value))
                    if cached_key.0 == pool_tag
                        && cached_key.1 == worker_id
                        && cached_key.2 == section =>
                {
                    Some(*cached_value)
                }
                _ => {
                    let section_key = (pool_tag.to_string(), worker_id, section.to_string());
                    match (
                        section_fold_plan_by_key.get(&section_key),
                        worker_index_by_key.get(&(pool_tag.to_string(), worker_id)),
                    ) {
                        (Some(fold_plan), Some(&worker_index)) => {
                            cached_plan = Some((section_key, (fold_plan, worker_index)));
                            Some((fold_plan, worker_index))
                        }
                        _ => None,
                    }
                }
            };
            let Some((fold_plan, worker_index)) = resolved_plan else {
                continue;
            };
            sampled_rows += 1;
            workers[worker_index].sampled_busy_ms += value_f64(total_times, row)?.max(0.0);

            if fold_plan.manifest.nodes.is_empty() {
                continue;
            }
            let (start, end) = (offsets[row] as usize, offsets[row + 1] as usize);
            let num_slots = fold_plan.location_id_by_slot.len();
            leaf_rungs_by_slot.clear();
            leaf_rungs_by_slot.resize(num_slots, [0.0; FOLD_RUNGS]);
            routed_share_by_slot.clear();
            routed_share_by_slot.resize(num_slots, None);
            // Null for a row in which no leaf reports routing imbalance.
            let row_imbalances = imbalances
                .filter(|(list, _)| list.is_valid(row))
                .map(|(list, values)| (list.value_offsets()[row] as usize, values));
            for (slot, value_index) in (start..end).enumerate().take(num_slots) {
                let imbalance_ms = row_imbalances
                    .map_or(0.0, |(offset, values)| values.value(offset + slot) as f64);
                let limits = leaf_limits(
                    fold_plan,
                    slot,
                    balanced_time_ms(times.value(value_index) as f64, imbalance_ms),
                    flops.value(value_index) as f64,
                    bytes.value(value_index) as f64,
                    hardware_bandwidth_gbps,
                    lock_batch_size,
                );
                leaf_rungs_by_slot[slot] = limits.rungs();
                if fold_plan.routed_experts_by_slot[slot] {
                    routed_share_by_slot[slot] = Some(limits.routed_share());
                }
            }
            let has_imbalance = row_imbalances.is_some();
            let row_rungs_ms = fold_plan.manifest.attribute(
                &mut balanced_fold,
                0,
                RankFold::Balanced,
                TieBreak::Split,
                1.0,
                |slot| leaf_rungs_by_slot.get(slot).copied().unwrap_or([0.0; FOLD_RUNGS]),
                |slot, contribution_ms| {
                    let Some(&location_id) = fold_plan.location_id_by_slot.get(slot) else {
                        return;
                    };
                    let cell = sampled_rungs_by_location_worker
                        .entry((location_id, worker_index))
                        .or_default();
                    for rung_index in 0..FOLD_RUNGS {
                        cell.rungs_ms[rung_index] += contribution_ms[rung_index];
                    }
                    if has_imbalance {
                        cell.routing_imbalance_ms -= contribution_ms[0];
                    }
                    if let Some(Some(share)) = routed_share_by_slot.get(slot) {
                        cell.routed_ms
                            .add_assign(routed_work(contribution_ms[FOLD_RUNGS - 1], *share));
                    }
                },
            );
            for rung_index in 0..FOLD_RUNGS {
                workers[worker_index].sampled_rungs_ms[rung_index] += row_rungs_ms[rung_index];
            }
            if has_imbalance {
                // The same fold at observed times; per leaf its contribution
                // minus the balanced one above is that leaf's routing share, and
                // the shares add up to this row's difference exactly.
                observed_ms_by_slot.clear();
                observed_ms_by_slot.extend(
                    (start..end)
                        .take(num_slots)
                        .map(|value_index| [times.value(value_index) as f64]),
                );
                observed_ms_by_slot.resize(num_slots, [0.0]);
                let [observed_row_ms] = fold_plan.manifest.attribute(
                    &mut observed_fold,
                    0,
                    RankFold::Balanced,
                    TieBreak::Split,
                    1.0,
                    |slot| observed_ms_by_slot.get(slot).copied().unwrap_or([0.0]),
                    |slot, [contribution_ms]| {
                        let Some(&location_id) = fold_plan.location_id_by_slot.get(slot) else {
                            return;
                        };
                        sampled_rungs_by_location_worker
                            .entry((location_id, worker_index))
                            .or_default()
                            .routing_imbalance_ms += contribution_ms;
                    },
                );
                workers[worker_index].sampled_routing_imbalance_ms +=
                    observed_row_ms - row_rungs_ms[0];
            }
        }
    }
    Ok(sampled_rows)
}

/// The cost_log column of per-slot routing imbalance (ms).
pub(crate) const ROUTING_IMBALANCE_COLUMN: &str = "slot_routing_imbalance_ms";

/// `", slot_routing_imbalance_ms"` when the run's cost_log has the column, else
/// `""`: a log written before any leaf could report routing imbalance has none,
/// which reads exactly as "no leaf reported one".
pub(crate) async fn routing_imbalance_projection(ctx: &SessionContext) -> Result<&'static str> {
    let table = ctx.table("cost_log").await?;
    Ok(
        if table
            .schema()
            .field_with_name(None, ROUTING_IMBALANCE_COLUMN)
            .is_ok()
        {
            ", slot_routing_imbalance_ms"
        } else {
            ""
        },
    )
}

/// A leaf's time at a balanced routed-expert histogram: the logged time minus
/// the routing imbalance the leaf reported (zero for every other leaf).
pub(crate) fn balanced_time_ms(observed_time_ms: f64, routing_imbalance_ms: f64) -> f64 {
    (observed_time_ms - routing_imbalance_ms.max(0.0)).max(0.0)
}

/// The resource a leaf's limits divide by.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum LeafBound {
    /// FLOPs at a tensor-core rate.
    Compute,
    /// HBM bytes at a memory rate.
    Memory,
    /// Bytes moved per GPU at a link rate (a communication leaf).
    Network,
}

impl LeafBound {
    pub(crate) fn wire_name(self) -> &'static str {
        match self {
            Self::Compute => "compute",
            Self::Memory => "memory",
            Self::Network => "network",
        }
    }
}

/// One leaf's per-rung times (ms) for one row: the per-leaf substitution every
/// rung folds. The whole-run, exact-iteration and scoped ladders and the
/// per-kernel gap payload all call [`leaf_limits`], so a rung means the same at
/// every scope.
#[derive(Clone, Copy, Debug)]
pub(crate) struct LeafLimits {
    /// The resource the hardware limit divides by: a fused leaf whose network
    /// bytes at the link outlast its local work reads `Network`.
    pub(crate) bound: LeafBound,
    /// Bytes the leaf moves per GPU over the interconnect: a communication
    /// leaf's logged bytes, a fused leaf's FLOPs (or, without FLOPs, HBM bytes)
    /// × its config's network bytes per unit, else 0.
    pub(crate) network_bytes: f64,
    /// A local leaf's HBM bytes (0 for a communication leaf).
    pub(crate) local_bytes: f64,
    /// R2: the predicted / observed time.
    pub(crate) observed_ms: f64,
    /// R3: at the config's best grid rate (locked: = observed).
    pub(crate) per_config_best_ms: f64,
    /// R4a: at the sustained rate (network: the burst rate; no sustained link
    /// rate is measured).
    pub(crate) sustained_ms: f64,
    /// R4b: at the best measured (burst) rate.
    pub(crate) achievable_ms: f64,
    /// R5: at the GPU spec peak (network: one-way interconnect bandwidth).
    pub(crate) hardware_ms: f64,
    /// R5 of the leaf's local work alone, before the network floor of a kind
    /// that fuses communication (= `hardware_ms` for every other leaf).
    pub(crate) local_hardware_ms: f64,
    /// Whether the local work divides by the compute peak (else HBM).
    pub(crate) local_uses_compute: bool,
}

impl LeafLimits {
    /// `[R2, R3, R4a, R4b, R5]`, the fold's order.
    pub(crate) fn rungs(&self) -> [f64; FOLD_RUNGS] {
        [
            self.observed_ms,
            self.per_config_best_ms,
            self.sustained_ms,
            self.achievable_ms,
            self.hardware_ms,
        ]
    }

    /// The fraction of R5 that is the leaf's local work, and whether that work
    /// is compute-bound: what a routed-expert leaf keeps as necessary work.
    pub(crate) fn routed_share(&self) -> (f64, bool) {
        let share = if self.hardware_ms > 0.0 {
            (self.local_hardware_ms / self.hardware_ms).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (share, self.local_uses_compute)
    }
}

/// A routed-expert leaf's necessary work for one R5 contribution of it.
pub(crate) fn routed_work(hardware_contribution: f64, (share, compute): (f64, bool)) -> RoutedWork {
    let local = hardware_contribution * share;
    if compute {
        RoutedWork {
            compute: local,
            memory: 0.0,
        }
    } else {
        RoutedWork {
            compute: 0.0,
            memory: local,
        }
    }
}

/// One leaf's limits. A communication leaf is limited like any other: its
/// bytes (moved per GPU) at the plan's link rates for that slot. Unlocked
/// analysis uses the bound class R3 chose from the config's large-grid peaks;
/// locked analysis classifies the current point against the ridge
/// (`hardware_bandwidth_gbps` is HBM, for that ridge).
///
/// A leaf whose kind fuses communication into compute is a local leaf: each
/// rung is its FLOPs or HBM bytes at that rung's rate, but never below its
/// network bytes at the one-way interconnect, which no rate past the link can
/// beat (`limit = max(local limit, network bytes / link)`, still capped by the
/// rung above).
pub(crate) fn leaf_limits(
    fold_plan: &SectionFoldPlan,
    slot: usize,
    observed_time_ms: f64,
    leaf_flops: f64,
    leaf_bytes: f64,
    hardware_bandwidth_gbps: f64,
    lock_batch_size: bool,
) -> LeafLimits {
    let is_communication = fold_plan.is_communication_by_slot[slot];
    let uses_compute_throughput = if lock_batch_size {
        current_point_uses_compute_throughput(
            leaf_flops,
            leaf_bytes,
            is_communication,
            fold_plan.hardware_peak_tflops_by_slot[slot],
            hardware_bandwidth_gbps,
        )
    } else {
        fold_plan.r3_uses_compute_throughput_by_slot[slot]
    };
    let per_config_best_ms = leaf_per_config_best_ms(
        lock_batch_size,
        observed_time_ms,
        leaf_flops,
        leaf_bytes,
        uses_compute_throughput,
        fold_plan.grid_peak_tflops_by_slot[slot],
        fold_plan.grid_peak_gbps_by_slot[slot],
    );
    // R4a, R4b and R5 reuse the basis R3 chose (or the locked current point):
    // the same work at the sustained rate, at the best measured one, then at
    // the spec peak. Each is bounded by the rung above it.
    let sustained_ms = leaf_selected_throughput_ms(
        per_config_best_ms,
        leaf_flops,
        leaf_bytes,
        uses_compute_throughput,
        fold_plan.sustained_peak_tflops_by_slot[slot],
        fold_plan.sustained_peak_gbps_by_slot[slot],
    );
    let achievable_ms = leaf_selected_throughput_ms(
        sustained_ms,
        leaf_flops,
        leaf_bytes,
        uses_compute_throughput,
        fold_plan.achievable_peak_tflops_by_slot[slot],
        fold_plan.achievable_peak_gbps_by_slot[slot],
    );
    let hardware_ms = leaf_selected_throughput_ms(
        achievable_ms,
        leaf_flops,
        leaf_bytes,
        uses_compute_throughput,
        fold_plan.hardware_peak_tflops_by_slot[slot],
        fold_plan.hardware_peak_gbps_by_slot[slot],
    );
    let fused_network_bytes = if is_communication {
        0.0
    } else {
        (leaf_flops * fold_plan.network_bytes_per_flop_by_slot[slot]
            + leaf_bytes * fold_plan.network_bytes_per_byte_by_slot[slot])
            .max(0.0)
    };
    let network_floor_ms = if fused_network_bytes > 0.0 && fold_plan.link_gbps > 0.0 {
        fused_network_bytes / fold_plan.link_gbps / 1e6
    } else {
        0.0
    };
    // The floor applies down the chain, each rung still capped by the one above.
    let per_config_best_ms = per_config_best_ms
        .max(network_floor_ms)
        .min(observed_time_ms);
    let sustained_ms = sustained_ms.max(network_floor_ms).min(per_config_best_ms);
    let achievable_ms = achievable_ms.max(network_floor_ms).min(sustained_ms);
    let network_bound = network_floor_ms > 0.0 && network_floor_ms >= hardware_ms;
    let local_hardware_ms = hardware_ms;
    let hardware_ms = hardware_ms.max(network_floor_ms).min(achievable_ms);
    LeafLimits {
        bound: if is_communication || network_bound {
            LeafBound::Network
        } else if uses_compute_throughput {
            LeafBound::Compute
        } else {
            LeafBound::Memory
        },
        network_bytes: if is_communication {
            leaf_bytes
        } else {
            fused_network_bytes
        },
        local_bytes: if is_communication { 0.0 } else { leaf_bytes },
        observed_ms: observed_time_ms,
        per_config_best_ms,
        sustained_ms,
        achievable_ms,
        hardware_ms,
        local_hardware_ms: local_hardware_ms.min(hardware_ms),
        local_uses_compute: uses_compute_throughput,
    }
}

fn sql_string_literal(value: &str) -> String {
    value.replace('\'', "''")
}

/// Apply one already-selected productive-throughput unit. Unlocked R3 calls
/// this with profiled grid peaks; R4a with the sustained GEMM / copy rates, R4b
/// with the best measured ones and R5 with hardware peaks, all under either the unlocked grid
/// classification or the locked current-point classification.
fn leaf_selected_throughput_ms(
    observed_upper_bound_ms: f64,
    work_flops: f64,
    traffic_bytes: f64,
    uses_compute_throughput: bool,
    ceiling_tflops: f64,
    ceiling_gbps: f64,
) -> f64 {
    let candidate_ms = if uses_compute_throughput && ceiling_tflops > 0.0 && work_flops > 0.0 {
        Some(work_flops / ceiling_tflops / 1e9)
    } else if !uses_compute_throughput && ceiling_gbps > 0.0 && traffic_bytes > 0.0 {
        Some(traffic_bytes / ceiling_gbps / 1e6)
    } else {
        None
    };
    candidate_ms
        .unwrap_or(observed_upper_bound_ms)
        .min(observed_upper_bound_ms)
        .max(0.0)
}

fn leaf_per_config_best_ms(
    lock_batch_size: bool,
    observed_time_ms: f64,
    work_flops: f64,
    traffic_bytes: f64,
    uses_compute_throughput: bool,
    grid_peak_tflops: f64,
    grid_peak_gbps: f64,
) -> f64 {
    if lock_batch_size {
        return observed_time_ms;
    }
    let selected_ms = leaf_selected_throughput_ms(
        observed_time_ms,
        work_flops,
        traffic_bytes,
        uses_compute_throughput,
        grid_peak_tflops,
        grid_peak_gbps,
    );
    if uses_compute_throughput || grid_peak_tflops <= 0.0 || work_flops <= 0.0 {
        return selected_ms;
    }
    // A leaf below the GPU ridge can still be capped by its own compute rate
    // (KDA chunk prefill: ~126 FLOP/B, MMA-bound near 138 TFLOP/s at ~1 TB/s).
    // Its bytes scale with its work, so both fitted grid rates bound it.
    let compute_floor_ms = work_flops / grid_peak_tflops / 1e9;
    selected_ms.max(compute_floor_ms).min(observed_time_ms)
}

fn current_point_uses_compute_throughput(
    work_flops: f64,
    traffic_bytes: f64,
    is_communication: bool,
    hardware_peak_tflops: f64,
    hardware_bandwidth_gbps: f64,
) -> bool {
    if is_communication
        || work_flops <= 0.0
        || hardware_peak_tflops <= 0.0
        || hardware_bandwidth_gbps <= 0.0
    {
        return false;
    }
    if traffic_bytes <= 0.0 {
        return true;
    }
    let current_arithmetic_intensity_flops_per_byte = work_flops / traffic_bytes;
    let hardware_ridge_flops_per_byte = hardware_peak_tflops * 1_000.0 / hardware_bandwidth_gbps;
    current_arithmetic_intensity_flops_per_byte >= hardware_ridge_flops_per_byte
}

#[cfg(test)]
mod tests {
    use super::{
        current_point_uses_compute_throughput, leaf_per_config_best_ms, leaf_selected_throughput_ms,
    };

    #[test]
    fn r3_uses_only_the_classified_throughput_basis() {
        let compute_ms = leaf_selected_throughput_ms(10.0, 2.0e12, 9.0e9, true, 1_000.0, 1_000.0);
        let memory_ms = leaf_selected_throughput_ms(10.0, 2.0e12, 9.0e9, false, 1_000.0, 1_000.0);

        assert_eq!(compute_ms, 2.0);
        assert_eq!(memory_ms, 9.0);
    }

    #[test]
    fn locked_batch_classifies_each_current_operating_point() {
        assert!(current_point_uses_compute_throughput(
            400.0, 1.0, false, 900.0, 3_000.0
        ));
        assert!(!current_point_uses_compute_throughput(
            100.0, 1.0, false, 900.0, 3_000.0
        ));
        assert!(!current_point_uses_compute_throughput(
            400.0, 1.0, true, 900.0, 3_000.0
        ));
    }

    #[test]
    fn r3_bounds_a_bandwidth_leaf_by_its_own_compute_peak_too() {
        // 2 TFLOP at a 1,000 TFLOP/s grid peak is 2 ms; 1 GB at 1,000 GB/s is 1 ms.
        assert_eq!(
            leaf_per_config_best_ms(false, 10.0, 2.0e12, 1.0e9, false, 1_000.0, 1_000.0),
            2.0
        );
        // Neither floor exceeds the observed time.
        assert_eq!(
            leaf_per_config_best_ms(false, 1.5, 2.0e12, 1.0e9, false, 1_000.0, 1_000.0),
            1.5
        );
        // A compute-classified leaf keeps the compute basis alone.
        assert_eq!(
            leaf_per_config_best_ms(false, 10.0, 2.0e12, 9.0e9, true, 1_000.0, 1_000.0),
            2.0
        );
    }

    #[test]
    fn locked_batch_makes_r3_identical_to_r2() {
        assert_eq!(
            leaf_per_config_best_ms(true, 7.0, 2.0e12, 9.0e9, true, 1_000.0, 1_000.0),
            7.0
        );
    }
}

fn string_column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a StringArray> {
    col(batch, name)?
        .as_any()
        .downcast_ref::<StringArray>()
        .ok_or_else(|| anyhow!("`{name}` is not a Utf8 array"))
}

/// A nullable `List<f32>` column that may be absent from the batch:
/// `(list, flat_values)`, or `None` when the batch does not carry it.
fn optional_list_f32_column<'a>(
    batch: &'a RecordBatch,
    name: &str,
) -> Result<Option<(&'a ListArray, &'a Float32Array)>> {
    let Some(column) = batch.column_by_name(name) else {
        return Ok(None);
    };
    let list = column
        .as_any()
        .downcast_ref::<ListArray>()
        .ok_or_else(|| anyhow!("`{name}` is not a List array"))?;
    let vals = list
        .values()
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| anyhow!("`{name}` is not List<f32>"))?;
    Ok(Some((list, vals)))
}

/// Downcast a cost_log `List<f32>` column to `(list_offsets, flat_values)`.
fn list_f32_column<'a>(
    batch: &'a RecordBatch,
    name: &str,
) -> Result<(&'a [i32], &'a Float32Array)> {
    let list = col(batch, name)?
        .as_any()
        .downcast_ref::<ListArray>()
        .ok_or_else(|| anyhow!("`{name}` is not a List array"))?;
    let vals = list
        .values()
        .as_any()
        .downcast_ref::<Float32Array>()
        .ok_or_else(|| anyhow!("`{name}` is not List<f32>"))?;
    Ok((list.value_offsets(), vals))
}

#[cfg(test)]
mod routing_imbalance_tests {
    use std::collections::{BTreeMap, HashMap};
    use std::sync::Arc;

    use arrow_array::builder::{Float32Builder, ListBuilder};
    use arrow_array::{
        Float64Array, ListArray, RecordBatch, StringArray, UInt16Array, UInt64Array,
    };
    use arrow_schema::{DataType, Field, Schema};
    use datafusion::prelude::SessionContext;
    use serde_json::json;

    use super::super::compute_dtype::ComputeDtypeFields;
    use super::super::prepare::{self, SectionFoldPlan};
    use super::super::spec::load_gpu_spec;
    use super::super::{achievable, grid_peaks};
    use super::{accumulate_fold, LocationFold, WorkerFoldAccumulator};
    use crate::trace::manifest::{FlatCostNode, Manifest, ManifestDoc, ManifestSection};
    use cost_tree::LeafDesc;

    type Plans = HashMap<(String, u16, String), SectionFoldPlan>;

    /// `Sum(Max(attention on rank 0, attention on rank 1), fused EP MoE)`.
    fn plans() -> (Plans, f64) {
        let leaf = |name: &str| LeafDesc {
            name: name.to_owned(),
            kind: "rms_norm".to_owned(),
            kernel_config: json!({"dtype": "bf16"}),
        };
        let manifest = Manifest {
            slots: vec![leaf("attn"), leaf("attn"), leaf("moe")],
            nodes: vec![
                FlatCostNode::Sum { children: 1..3 },
                FlatCostNode::Max {
                    overlap: 1.0,
                    children: 3..5,
                },
                FlatCostNode::Leaf(2),
                FlatCostNode::Leaf(0),
                FlatCostNode::Leaf(1),
            ],
            node_labels: vec![None; 5],
            contention_rule: cost_tree::ContentionRule::CURRENT,
            slot_origins: Vec::new(),
        };
        let doc = ManifestDoc {
            sections: vec![ManifestSection {
                section: "iter".to_owned(),
                manifest,
            }],
        };
        let root = std::env::current_dir()
            .unwrap()
            .ancestors()
            .find(|path| path.join("gpu/spec.json").is_file())
            .expect("find gpu/spec.json")
            .to_path_buf();
        let spec = load_gpu_spec(&root, "H200").expect("H200 catalog entry").1;
        let (_, plans) = prepare::build_section_fold_plans(
            &BTreeMap::from([(("unified".to_owned(), 0), doc)]),
            &grid_peaks::GridPeakCatalog::for_test(&[]),
            &achievable::AchievablePeaks::for_test(&[], 0.0),
            &spec,
            &ComputeDtypeFields::default(),
        );
        (plans, spec.mem_bandwidth_gbps)
    }

    fn f32_lists(rows: &[Option<Vec<f32>>]) -> ListArray {
        let mut builder = ListBuilder::new(Float32Builder::new()).with_field(Arc::new(Field::new(
            "item",
            DataType::Float32,
            false,
        )));
        for row in rows {
            match row {
                Some(values) => {
                    builder.values().append_slice(values);
                    builder.append(true);
                }
                None => builder.append_null(),
            }
        }
        builder.finish()
    }

    /// Two iterations with the same leaf times: the MoE leaf (10 ms) reports
    /// `imbalance` ms of routing imbalance in each, or the column is absent.
    /// Its 4.8 GB at H200's 4.8 TB/s HBM is a ~1 ms hardware limit.
    fn cost_log(imbalance: Option<[Option<Vec<f32>>; 2]>) -> RecordBatch {
        let list = |name: &str, nullable: bool| {
            Field::new(
                name,
                DataType::List(Arc::new(Field::new("item", DataType::Float32, false))),
                nullable,
            )
        };
        let mut fields = vec![
            Field::new("pool_tag", DataType::Utf8, false),
            Field::new("worker_id", DataType::UInt16, false),
            Field::new("iter_id", DataType::UInt64, false),
            Field::new("section", DataType::Utf8, false),
            Field::new("total_time_ms", DataType::Float64, false),
            list("slot_time_ms", false),
            list("slot_flops", false),
            list("slot_bytes", false),
        ];
        let times = Some(vec![2.0, 4.0, 10.0]);
        let mut columns: Vec<Arc<dyn arrow_array::Array>> = vec![
            Arc::new(StringArray::from(vec!["unified"; 2])),
            Arc::new(UInt16Array::from(vec![0, 0])),
            Arc::new(UInt64Array::from(vec![0, 1])),
            Arc::new(StringArray::from(vec!["iter"; 2])),
            Arc::new(Float64Array::from(vec![14.0, 14.0])),
            Arc::new(f32_lists(&[times.clone(), times])),
            Arc::new(f32_lists(&[Some(vec![0.0; 3]), Some(vec![0.0; 3])])),
            Arc::new(f32_lists(&[
                Some(vec![0.0, 0.0, 4.8e9]),
                Some(vec![0.0, 0.0, 4.8e9]),
            ])),
        ];
        if let Some(rows) = imbalance {
            fields.push(list(super::ROUTING_IMBALANCE_COLUMN, true));
            columns.push(Arc::new(f32_lists(&rows)));
        }
        RecordBatch::try_new(Arc::new(Schema::new(fields)), columns).unwrap()
    }

    async fn fold(
        batch: RecordBatch,
        lock_batch_size: bool,
    ) -> (
        WorkerFoldAccumulator,
        HashMap<(u32, usize), LocationFold>,
        Plans,
    ) {
        let (plans, bandwidth) = plans();
        let ctx = SessionContext::new();
        ctx.register_batch("cost_log", batch).unwrap();
        let mut workers = vec![WorkerFoldAccumulator {
            pool_tag: "unified".to_owned(),
            worker_id: 0,
            gpu_count: 2.0,
            busy_ms: 28.0,
            span_ms: 28.0,
            sampled_busy_ms: 0.0,
            sampled_rungs_ms: [0.0; super::FOLD_RUNGS],
            sampled_routing_imbalance_ms: 0.0,
        }];
        let mut cells = HashMap::new();
        accumulate_fold(
            &ctx,
            1,
            bandwidth,
            lock_batch_size,
            &plans,
            &HashMap::from([(("unified".to_owned(), 0), 0)]),
            &mut workers,
            &mut cells,
        )
        .await
        .unwrap();
        (workers.remove(0), cells, plans)
    }

    fn bandwidth() -> f64 {
        plans().1
    }

    fn moe_location(plans: &Plans) -> u32 {
        plans[&("unified".to_owned(), 0, "iter".to_owned())].location_id_by_slot[2]
    }

    #[tokio::test]
    async fn routing_imbalance_leaves_balanced_and_reconciles_in_both_modes() {
        for lock_batch_size in [true, false] {
            // Iteration 0 reports none (null row), iteration 1 reports 3 ms.
            let rows = [None, Some(vec![0.0, 0.0, 3.0])];
            let (worker, cells, plans) = fold(cost_log(Some(rows)), lock_batch_size).await;
            // R2: mean(2, 4) + 10, then mean(2, 4) + 7.
            assert_eq!(worker.sampled_rungs_ms[0], 13.0 + 10.0);
            // The observed fold is 26: the routing share is exactly 3.
            assert_eq!(worker.sampled_routing_imbalance_ms, 3.0);
            // Every lower rung starts from the balanced time; R5 is the MoE's
            // ~1 ms of bytes plus the attention mean in both rows.
            assert!(worker
                .sampled_rungs_ms
                .windows(2)
                .all(|pair| pair[0] >= pair[1]));
            let moe_hardware_ms = f64::from(4.8e9_f32) / bandwidth() / 1e6;
            assert!((worker.sampled_rungs_ms[4] - 2.0 * (3.0 + moe_hardware_ms)).abs() < 1e-9);
            // Per location: the MoE carries all of it, attention none.
            let moe = moe_location(&plans);
            let mut total = 0.0;
            for ((location, _), cell) in &cells {
                if *location == moe {
                    assert_eq!(cell.routing_imbalance_ms, 3.0);
                    assert_eq!(cell.rungs_ms[0], 17.0);
                } else {
                    assert_eq!(cell.routing_imbalance_ms, 0.0);
                }
                total += cell.rungs_ms[0];
            }
            assert_eq!(total, worker.sampled_rungs_ms[0]);
        }
    }

    /// A log without the column, or with only null rows, folds exactly as
    /// before: the routing imbalance is zero and every rung is unchanged.
    #[tokio::test]
    async fn runs_without_routing_imbalance_fold_identically() {
        for lock_batch_size in [true, false] {
            let (absent, _, _) = fold(cost_log(None), lock_batch_size).await;
            let (null, _, _) = fold(cost_log(Some([None, None])), lock_batch_size).await;
            assert_eq!(absent.sampled_rungs_ms, null.sampled_rungs_ms);
            assert_eq!(absent.sampled_rungs_ms[0], 26.0);
            assert_eq!(absent.sampled_routing_imbalance_ms, 0.0);
            assert_eq!(null.sampled_routing_imbalance_ms, 0.0);
        }
    }
}
