//! `KvSampler` — the per-worker `kv_snapshot` stream **and** the KV-pool
//! occupancy sampling policy.
//!
//! Every other stream records exactly what it is handed, but a KV pool changes every
//! iteration, so logging each iteration's occupancy verbatim would be as chatty as
//! `cost_log`. Instead the worker `submit`s its per-group occupancy every
//! iteration (a dumb producer, holding no sampling state) and the sampler decides
//! what becomes a row:
//!   - a **running max** of `active_kv` over each throttle window, so decimated
//!     sampling never hides the true occupancy peak (the "current size");
//!     `retained_prefix_kv` is captured from the same submit that set that peak,
//!     preserving it as a component of `active_kv` rather than an unrelated max;
//!   - a **stride throttle** — one row per `stride` submits — plus a baseline row
//!     on the first submit (a t≈0 anchor) and a tail row on drop (the
//!     endpoint), so the series always has both ends;
//!   - `projected_peak` / `promised_kv` are sampled at emit time — they are already
//!     forward-looking, so a running max would buy nothing.
//!
//! The worker opens one when a log dir is available and calls
//! [`submit`](KvSampler::submit) per group per iteration; the whole policy lives
//! here, not in the worker.

use std::path::Path;

use common::{Time, WorkerId};
use crate::log::parquet_writer::StreamingParquetWriter;
use crate::log::rows::{kv_to_record_batch, KvSnapshotEntry};
use crate::log::schemas::kv_snapshot_schema;
use crate::log::stream::{worker_parquet, RowStream};

/// The occupancy figures a worker hands the sampler each iteration, all in tokens.
/// `active_kv` is the committed KV *now*, including retained prefix-cache entries;
/// `retained_prefix_kv` is that prefix component. `projected_peak` is the max the
/// currently-admitted set will reach as it drains; `promised_kv` is admitted-but-
/// not-yet-realized. See [`KvSampler::submit`].
#[derive(Clone, Copy, Debug)]
pub struct KvSubmit {
    pub active_kv: u64,
    pub retained_prefix_kv: u64,
    pub projected_peak: u64,
    pub promised_kv: u64,
}

/// Per-group sampling accumulator. `window_count` is the stride counter (submits
/// since the last emitted row); `peak_active` is the running max of `active_kv`
/// over that window and `retained_prefix_at_peak_active` is the prefix component
/// captured at the same submit. The `last_*` fields hold the most recent submit
/// so dropping the sampler can emit a tail row at the true endpoint.
#[derive(Clone, Copy, Default)]
struct Slot {
    window_count: u32,
    peak_active: u64,
    retained_prefix_at_peak_active: u64,
    emitted_any: bool,
    /// Un-emitted window data is buffered (a tail row is owed at flush).
    pending: bool,
    last_time_ms: f64,
    last_projected_peak: u64,
    last_promised: u64,
}

/// Runs the sampling policy for one worker and writes the emitted rows to
/// `raw/kv_snapshot/worker_<pool_tag>_<id>.parquet`.
pub struct KvSampler {
    rows: RowStream<KvSnapshotEntry>,
    /// Per-group accumulators, indexed by `group_id` (length = `num_groups`).
    slots: Vec<Slot>,
    /// Emit one row every `stride` submits (>= 1; a value of 1 logs every submit).
    stride: u32,
    worker_id: WorkerId,
}

impl KvSampler {
    pub fn open(
        log_dir: &Path,
        pool_tag: &'static str,
        worker_id: WorkerId,
        num_groups: usize,
        stride: u32,
    ) -> Self {
        let path = worker_parquet(log_dir, "kv_snapshot", pool_tag, worker_id);
        Self {
            rows: RowStream::open(
                StreamingParquetWriter::new(path, kv_snapshot_schema()),
                move |rows: &[KvSnapshotEntry]| kv_to_record_batch(pool_tag, rows),
            ),
            slots: vec![Slot::default(); num_groups.max(1)],
            stride: stride.max(1),
            worker_id,
        }
    }

    /// Feed one group's occupancy for this iteration. A row is emitted only on the
    /// baseline / every `stride`th submit (its `active_kv` is the window running
    /// max).
    pub fn submit(&mut self, group_id: u16, occupancy: KvSubmit, now: Time) {
        debug_assert!(
            occupancy.retained_prefix_kv <= occupancy.active_kv,
            "retained prefix KV must be a component of active KV"
        );
        let stride = self.stride;
        let slot = &mut self.slots[group_id as usize];
        // Keep the prefix component paired with the active sample. Independent
        // maxima could fabricate a composition that never existed. On equal
        // active peaks, retain the later composition so the emitted point is as
        // close as possible to the window endpoint.
        if slot.window_count == 0 || occupancy.active_kv >= slot.peak_active {
            slot.peak_active = occupancy.active_kv;
            slot.retained_prefix_at_peak_active = occupancy.retained_prefix_kv;
        }
        slot.last_time_ms = now.as_ms();
        slot.last_projected_peak = occupancy.projected_peak;
        slot.last_promised = occupancy.promised_kv;
        slot.window_count += 1;
        // Baseline anchors the series at the first submit; afterwards emit once the
        // window fills `stride` submits.
        let emit = !slot.emitted_any || slot.window_count >= stride;
        if !emit {
            slot.pending = true;
            return;
        }
        let row = KvSnapshotEntry {
            worker_id: self.worker_id.0,
            group_id,
            time_ms: slot.last_time_ms,
            active_kv: slot.peak_active,
            retained_prefix_kv: slot.retained_prefix_at_peak_active,
            projected_peak: slot.last_projected_peak,
            promised_kv: slot.last_promised,
        };
        slot.emitted_any = true;
        slot.window_count = 0;
        slot.peak_active = 0;
        slot.retained_prefix_at_peak_active = 0;
        slot.pending = false;
        self.rows.record(row);
    }
}

impl Drop for KvSampler {
    /// Any group whose last window never reached `stride` still owes one row at
    /// its final sampled state, so every series ends at its last activity.
    fn drop(&mut self) {
        for (group_id, slot) in self.slots.iter().enumerate() {
            if slot.pending {
                self.rows.record(KvSnapshotEntry {
                    worker_id: self.worker_id.0,
                    group_id: group_id as u16,
                    time_ms: slot.last_time_ms,
                    active_kv: slot.peak_active,
                    retained_prefix_kv: slot.retained_prefix_at_peak_active,
                    projected_peak: slot.last_projected_peak,
                    promised_kv: slot.last_promised,
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs::File;

    use arrow_array::{UInt16Array, UInt64Array};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use tempfile::tempdir;

    fn sub(active_kv: u64, retained_prefix_kv: u64) -> KvSubmit {
        KvSubmit {
            active_kv,
            retained_prefix_kv,
            projected_peak: active_kv,
            promised_kv: 0,
        }
    }

    /// baseline + stride throttle + running-max + tail, end to end through the
    /// on-disk parquet. stride=3, one group; the submit sequence is chosen so the
    /// window max (50) lands strictly between two emit points, proving decimation
    /// does not hide the peak.
    #[test]
    fn throttle_running_max_baseline_and_tail() {
        let dir = tempdir().unwrap();
        let mut kv = KvSampler::open(dir.path(), "main", WorkerId(0), 1, 3);
        // #1 baseline → row @10; #2/#3 accumulate; #4 fills stride → row @50.
        // The equal active peak at #4 replaces #2's prefix component, proving the
        // two columns remain paired. #5 pending → tail @5.
        for (submit_index, (active_kv, retained_prefix_kv)) in
            [(10u64, 1u64), (50, 7), (20, 9), (50, 11), (5, 2)]
                .iter()
                .enumerate()
        {
            kv.submit(
                0,
                sub(*active_kv, *retained_prefix_kv),
                Time::from_ms(submit_index as f64),
            );
        }
        drop(kv);

        let path = dir.path().join("raw/kv_snapshot/worker_main_0.parquet");
        assert!(path.exists());
        let mut reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&path).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let batch = reader.next().unwrap().unwrap();
        assert_eq!(batch.num_rows(), 3, "baseline + one stride emit + tail");
        let active = batch
            .column(4)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(
            active.values(),
            &[10, 50, 5],
            "window running max preserved"
        );
        let retained_prefix = batch
            .column(5)
            .as_any()
            .downcast_ref::<UInt64Array>()
            .unwrap();
        assert_eq!(
            retained_prefix.values(),
            &[1, 11, 2],
            "prefix occupancy must come from the active-peak submit"
        );
        // group_id column (index 2) is all group 0.
        let gid = batch
            .column(2)
            .as_any()
            .downcast_ref::<UInt16Array>()
            .unwrap();
        assert_eq!(gid.value(0), 0);
    }

    /// A group that never fills a stride still gets exactly one (baseline) row, and
    /// the tail does not duplicate it (baseline already cleared `pending`).
    #[test]
    fn single_submit_is_one_baseline_row() {
        let dir = tempdir().unwrap();
        let mut kv = KvSampler::open(dir.path(), "decode", WorkerId(2), 1, 8);
        kv.submit(0, sub(7, 3), Time::from_ms(1.0));
        drop(kv);

        let path = dir.path().join("raw/kv_snapshot/worker_decode_2.parquet");
        let mut reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&path).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let batch = reader.next().unwrap().unwrap();
        assert_eq!(
            batch.num_rows(),
            1,
            "baseline only; tail must not duplicate it"
        );
    }
}
