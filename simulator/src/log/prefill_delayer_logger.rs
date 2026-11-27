//! Per-worker streams of the SGLang prefill delayer (opt-in; no file without
//! it): `raw/prefill_delayer/<stem>.parquet`, one row per negotiated pass,
//! `raw/prefill_delayer_request/<stem>.parquet`, one row per admitted
//! request with the denied passes it waited through, and
//! `raw/prefill_delayer_rank/<stem>.parquet`, one row per pass and rank: why
//! the rank reported prefillable, the prefill it got, and, when a
//! prefillable rank got none, the admission check that stopped it
//! (diagnostic only; nothing reads it back). Threading follows
//! `PrefixCacheLogger`: the sim thread buffers rows, a writer thread encodes.

use std::path::Path;
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::{anyhow, Result};
use arrow_array::{
    BooleanArray, Float64Array, RecordBatch, StringArray, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};

use crate::common::WorkerId;
use crate::log::cost_logger::cost_artifact_stem;
use crate::log::parquet_writer::StreamingParquetWriter;

const STREAM_FLUSH_ROWS: usize = 8_192;
const CHANNEL_CAP: usize = 64;

/// One negotiated pass.
#[derive(Clone, Copy, Debug)]
pub struct PrefillDelayerPassEntry {
    pub worker_id: u16,
    /// 1-based pass index.
    pub pass: u64,
    /// The shell's iteration count when the pass formed (the next iteration's
    /// index if it runs one).
    pub iteration: u64,
    pub time_ms: f64,
    /// `all`, `none` or `mixed` prefillable ranks.
    pub status: &'static str,
    pub allow: bool,
    /// SGLang's `output_reason` (empty when no rank could prefill).
    pub reason: &'static str,
    pub num_prefillable: u32,
    /// Ranks out of the all/mixed status: their head is refused only for KV.
    pub num_neutral: u32,
    pub num_watermark: u32,
    /// The wait this pass released: its delayed passes and simulated time.
    pub wait_passes: u32,
    pub wait_ms: f64,
    /// Any rank scheduled a prefill request on this pass.
    pub actual_execution: bool,
    pub max_prefill_bs_max: u32,
}

/// One rank on one negotiated pass (diagnostics; see
/// `worker::admission::prefill_delayer::RankDiag`).
#[derive(Clone, Copy, Debug)]
pub struct PrefillDelayerRankEntry {
    pub worker_id: u16,
    /// The pass row's `pass`, `iteration` and `time_ms`.
    pub pass: u64,
    pub iteration: u64,
    pub time_ms: f64,
    pub partition_id: u16,
    /// The pass's verdict.
    pub allow: bool,
    pub prefillable: bool,
    /// `started`, `landed`, `fresh_fits`, or `kv_blocked` for a neutral
    /// rank (not prefillable only for KV); empty when not
    /// prefillable.
    pub why: &'static str,
    /// Prefill tokens and requests scheduled on the rank this pass.
    pub prefill_tokens: u32,
    pub prefill_requests: u32,
    /// Why a prefillable rank got no prefill token; empty otherwise.
    pub zero_reason: &'static str,
    /// Where the rank's last fresh-admission pass stopped; empty when none ran.
    pub fresh_stop: &'static str,
    pub fresh_passes: u32,
    pub started: u32,
    pub started_unscheduled: u32,
    pub budget: u32,
    pub reads_started: u32,
    pub passed_over: u32,
    pub admitted: u32,
    pub waiting: u32,
    pub reading: u32,
    pub running: u32,
    pub token_usage: f64,
}

/// One admitted request.
#[derive(Clone, Copy, Debug)]
pub struct PrefillDelayerRequestEntry {
    pub worker_id: u16,
    pub partition_id: u16,
    pub request_id: u32,
    /// Admission time.
    pub time_ms: f64,
    /// Passes the delayer denied while the request was queued.
    pub prefill_delay_passes: u64,
}

pub fn prefill_delayer_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("pool_tag", DataType::Utf8, false),
        Field::new("worker_id", DataType::UInt16, false),
        Field::new("pass", DataType::UInt64, false),
        Field::new("iteration", DataType::UInt64, false),
        Field::new("time_ms", DataType::Float64, false),
        Field::new("status", DataType::Utf8, false),
        Field::new("allow", DataType::Boolean, false),
        Field::new("reason", DataType::Utf8, false),
        Field::new("num_prefillable", DataType::UInt32, false),
        Field::new("num_neutral", DataType::UInt32, false),
        Field::new("num_watermark", DataType::UInt32, false),
        Field::new("wait_passes", DataType::UInt32, false),
        Field::new("wait_ms", DataType::Float64, false),
        Field::new("actual_execution", DataType::Boolean, false),
        Field::new("max_prefill_bs_max", DataType::UInt32, false),
    ]))
}

pub fn prefill_delayer_request_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("pool_tag", DataType::Utf8, false),
        Field::new("worker_id", DataType::UInt16, false),
        Field::new("partition_id", DataType::UInt16, false),
        Field::new("request_id", DataType::UInt32, false),
        Field::new("time_ms", DataType::Float64, false),
        Field::new("prefill_delay_passes", DataType::UInt64, false),
    ]))
}

pub fn prefill_delayer_rank_schema() -> Arc<Schema> {
    let u32_field = |name: &str| Field::new(name, DataType::UInt32, false);
    Arc::new(Schema::new(vec![
        Field::new("pool_tag", DataType::Utf8, false),
        Field::new("worker_id", DataType::UInt16, false),
        Field::new("pass", DataType::UInt64, false),
        Field::new("iteration", DataType::UInt64, false),
        Field::new("time_ms", DataType::Float64, false),
        Field::new("partition_id", DataType::UInt16, false),
        Field::new("allow", DataType::Boolean, false),
        Field::new("prefillable", DataType::Boolean, false),
        Field::new("why", DataType::Utf8, false),
        u32_field("prefill_tokens"),
        u32_field("prefill_requests"),
        Field::new("zero_reason", DataType::Utf8, false),
        Field::new("fresh_stop", DataType::Utf8, false),
        u32_field("fresh_passes"),
        u32_field("started"),
        u32_field("started_unscheduled"),
        u32_field("budget"),
        u32_field("reads_started"),
        u32_field("passed_over"),
        u32_field("admitted"),
        u32_field("waiting"),
        u32_field("reading"),
        u32_field("running"),
        Field::new("token_usage", DataType::Float64, false),
    ]))
}

fn passes_to_record_batch(pool_tag: &str, rows: &[PrefillDelayerPassEntry]) -> Result<RecordBatch> {
    macro_rules! col {
        ($array:ident, $field:ident) => {
            Arc::new($array::from(
                rows.iter().map(|row| row.$field).collect::<Vec<_>>(),
            ))
        };
    }
    Ok(RecordBatch::try_new(
        prefill_delayer_schema(),
        vec![
            Arc::new(StringArray::from(vec![pool_tag; rows.len()])),
            col!(UInt16Array, worker_id),
            col!(UInt64Array, pass),
            col!(UInt64Array, iteration),
            col!(Float64Array, time_ms),
            col!(StringArray, status),
            col!(BooleanArray, allow),
            col!(StringArray, reason),
            col!(UInt32Array, num_prefillable),
            col!(UInt32Array, num_neutral),
            col!(UInt32Array, num_watermark),
            col!(UInt32Array, wait_passes),
            col!(Float64Array, wait_ms),
            col!(BooleanArray, actual_execution),
            col!(UInt32Array, max_prefill_bs_max),
        ],
    )?)
}

fn requests_to_record_batch(
    pool_tag: &str,
    rows: &[PrefillDelayerRequestEntry],
) -> Result<RecordBatch> {
    macro_rules! col {
        ($array:ident, $field:ident) => {
            Arc::new($array::from(
                rows.iter().map(|row| row.$field).collect::<Vec<_>>(),
            ))
        };
    }
    Ok(RecordBatch::try_new(
        prefill_delayer_request_schema(),
        vec![
            Arc::new(StringArray::from(vec![pool_tag; rows.len()])),
            col!(UInt16Array, worker_id),
            col!(UInt16Array, partition_id),
            col!(UInt32Array, request_id),
            col!(Float64Array, time_ms),
            col!(UInt64Array, prefill_delay_passes),
        ],
    )?)
}

fn ranks_to_record_batch(pool_tag: &str, rows: &[PrefillDelayerRankEntry]) -> Result<RecordBatch> {
    macro_rules! col {
        ($array:ident, $field:ident) => {
            Arc::new($array::from(
                rows.iter().map(|row| row.$field).collect::<Vec<_>>(),
            ))
        };
    }
    Ok(RecordBatch::try_new(
        prefill_delayer_rank_schema(),
        vec![
            Arc::new(StringArray::from(vec![pool_tag; rows.len()])),
            col!(UInt16Array, worker_id),
            col!(UInt64Array, pass),
            col!(UInt64Array, iteration),
            col!(Float64Array, time_ms),
            col!(UInt16Array, partition_id),
            col!(BooleanArray, allow),
            col!(BooleanArray, prefillable),
            col!(StringArray, why),
            col!(UInt32Array, prefill_tokens),
            col!(UInt32Array, prefill_requests),
            col!(StringArray, zero_reason),
            col!(StringArray, fresh_stop),
            col!(UInt32Array, fresh_passes),
            col!(UInt32Array, started),
            col!(UInt32Array, started_unscheduled),
            col!(UInt32Array, budget),
            col!(UInt32Array, reads_started),
            col!(UInt32Array, passed_over),
            col!(UInt32Array, admitted),
            col!(UInt32Array, waiting),
            col!(UInt32Array, reading),
            col!(UInt32Array, running),
            col!(Float64Array, token_usage),
        ],
    )?)
}

enum Chunk {
    Passes(Vec<PrefillDelayerPassEntry>),
    Requests(Vec<PrefillDelayerRequestEntry>),
    Ranks(Vec<PrefillDelayerRankEntry>),
}

/// Sim-thread handle of one worker's delayer streams. Failures warn and stop
/// logging; they never alter the simulation.
pub struct PrefillDelayerLogger {
    tx: Option<SyncSender<Chunk>>,
    handle: Option<JoinHandle<Result<()>>>,
    passes: Vec<PrefillDelayerPassEntry>,
    requests: Vec<PrefillDelayerRequestEntry>,
    ranks: Vec<PrefillDelayerRankEntry>,
    closed: bool,
}

impl PrefillDelayerLogger {
    pub fn open_opt(
        log_dir: Option<&Path>,
        pool_tag: &'static str,
        worker_id: WorkerId,
    ) -> Option<Self> {
        let directory = log_dir?;
        match Self::open(directory, pool_tag, worker_id) {
            Ok(logger) => Some(logger),
            Err(error) => {
                tracing::warn!("prefill_delayer disabled: failed to open writer: {error:#}");
                None
            }
        }
    }

    pub fn open(log_dir: &Path, pool_tag: &'static str, worker_id: WorkerId) -> Result<Self> {
        let stem = cost_artifact_stem(pool_tag, worker_id);
        let path = |stream: &str| -> Result<std::path::PathBuf> {
            let directory = log_dir.join("raw").join(stream);
            std::fs::create_dir_all(&directory)?;
            let path = directory.join(format!("{stem}.parquet"));
            let _ = std::fs::remove_file(&path);
            Ok(path)
        };
        let mut pass_writer =
            StreamingParquetWriter::new(path("prefill_delayer")?, prefill_delayer_schema());
        let mut request_writer = StreamingParquetWriter::new(
            path("prefill_delayer_request")?,
            prefill_delayer_request_schema(),
        );
        let mut rank_writer = StreamingParquetWriter::new(
            path("prefill_delayer_rank")?,
            prefill_delayer_rank_schema(),
        );
        let (tx, rx) = sync_channel::<Chunk>(CHANNEL_CAP);
        let handle = std::thread::Builder::new()
            .name("vibesim-prefill-delayer-logger".to_string())
            .spawn(move || -> Result<()> {
                for chunk in rx {
                    match chunk {
                        Chunk::Passes(rows) => {
                            pass_writer.write(&passes_to_record_batch(pool_tag, &rows)?)?;
                        }
                        Chunk::Requests(rows) => {
                            request_writer.write(&requests_to_record_batch(pool_tag, &rows)?)?;
                        }
                        Chunk::Ranks(rows) => {
                            rank_writer.write(&ranks_to_record_batch(pool_tag, &rows)?)?;
                        }
                    }
                }
                pass_writer.close()?;
                request_writer.close()?;
                rank_writer.close()?;
                Ok(())
            })?;
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
            passes: Vec::with_capacity(STREAM_FLUSH_ROWS),
            requests: Vec::new(),
            ranks: Vec::with_capacity(STREAM_FLUSH_ROWS),
            closed: false,
        })
    }

    pub fn record_pass(&mut self, entry: PrefillDelayerPassEntry) {
        if self.closed {
            return;
        }
        self.passes.push(entry);
        if self.passes.len() >= STREAM_FLUSH_ROWS {
            let rows = std::mem::take(&mut self.passes);
            self.send(Chunk::Passes(rows));
        }
    }

    pub fn record_request(&mut self, entry: PrefillDelayerRequestEntry) {
        if self.closed {
            return;
        }
        self.requests.push(entry);
        if self.requests.len() >= STREAM_FLUSH_ROWS {
            let rows = std::mem::take(&mut self.requests);
            self.send(Chunk::Requests(rows));
        }
    }

    pub fn record_rank(&mut self, entry: PrefillDelayerRankEntry) {
        if self.closed {
            return;
        }
        self.ranks.push(entry);
        if self.ranks.len() >= STREAM_FLUSH_ROWS {
            let rows = std::mem::take(&mut self.ranks);
            self.send(Chunk::Ranks(rows));
        }
    }

    fn send(&mut self, chunk: Chunk) {
        let sent = self.tx.as_ref().is_some_and(|tx| tx.send(chunk).is_ok());
        if !sent {
            let error = self.join_writer().err();
            tracing::warn!("prefill_delayer writer stopped: {error:?}");
            self.closed = true;
        }
    }

    fn join_writer(&mut self) -> Result<()> {
        drop(self.tx.take());
        match self.handle.take() {
            Some(handle) => handle
                .join()
                .map_err(|_| anyhow!("prefill-delayer writer thread panicked"))?,
            None => Ok(()),
        }
    }

    pub fn flush_all(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        if !self.passes.is_empty() {
            let rows = std::mem::take(&mut self.passes);
            self.send(Chunk::Passes(rows));
        }
        if !self.requests.is_empty() {
            let rows = std::mem::take(&mut self.requests);
            self.send(Chunk::Requests(rows));
        }
        if !self.ranks.is_empty() {
            let rows = std::mem::take(&mut self.ranks);
            self.send(Chunk::Ranks(rows));
        }
        self.closed = true;
        self.join_writer()
    }
}

impl Drop for PrefillDelayerLogger {
    fn drop(&mut self) {
        if let Err(error) = self.flush_all() {
            tracing::warn!("prefill_delayer flush failed: {error:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    #[test]
    fn writes_pass_and_request_rows() {
        let directory = tempfile::tempdir().unwrap();
        let mut logger = PrefillDelayerLogger::open(directory.path(), "main", WorkerId(2)).unwrap();
        logger.record_pass(PrefillDelayerPassEntry {
            worker_id: 2,
            pass: 1,
            iteration: 0,
            time_ms: 1.5,
            status: "mixed",
            allow: false,
            reason: "delay",
            num_prefillable: 1,
            num_neutral: 0,
            num_watermark: 0,
            wait_passes: 0,
            wait_ms: 0.0,
            actual_execution: false,
            max_prefill_bs_max: 3,
        });
        logger.record_request(PrefillDelayerRequestEntry {
            worker_id: 2,
            partition_id: 1,
            request_id: 7,
            time_ms: 2.0,
            prefill_delay_passes: 1,
        });
        for partition_id in 0..2 {
            logger.record_rank(PrefillDelayerRankEntry {
                worker_id: 2,
                pass: 1,
                iteration: 0,
                time_ms: 1.5,
                partition_id,
                allow: false,
                prefillable: partition_id == 0,
                why: if partition_id == 0 { "landed" } else { "" },
                prefill_tokens: 0,
                prefill_requests: 0,
                zero_reason: if partition_id == 0 { "delayed" } else { "" },
                fresh_stop: "gated",
                fresh_passes: 1,
                started: 0,
                started_unscheduled: 0,
                budget: 4096,
                reads_started: 0,
                passed_over: 0,
                admitted: 0,
                waiting: 3,
                reading: 1,
                running: 8,
                token_usage: 0.9,
            });
        }
        logger.flush_all().unwrap();
        for (stream, rows) in [
            ("prefill_delayer", 1),
            ("prefill_delayer_request", 1),
            ("prefill_delayer_rank", 2),
        ] {
            let path = directory
                .path()
                .join(format!("raw/{stream}/worker_main_2.parquet"));
            let reader =
                ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).unwrap())
                    .unwrap()
                    .build()
                    .unwrap();
            let total: usize = reader.map(|batch| batch.unwrap().num_rows()).sum();
            assert_eq!(total, rows, "{stream}");
        }
    }
}
