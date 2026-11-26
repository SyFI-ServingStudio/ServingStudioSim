//! A phase-switched server's copy-engine moves (opt-in; only such a server
//! writes the file): `raw/tp_copy/<stem>.parquet`, one row per move — a KDA
//! gather after prefill, a prefix hit's all-gather, or a finished context's
//! scatter at decode end. Threading follows `PrefixCacheLogger`: the sim
//! thread buffers rows, a writer thread encodes.

use std::path::Path;
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::Arc;
use std::thread::JoinHandle;

use anyhow::{anyhow, Result};
use arrow_array::{Float64Array, RecordBatch, StringArray, UInt16Array, UInt32Array, UInt64Array};
use arrow_schema::{DataType, Field, Schema};

use crate::common::WorkerId;
use crate::log::cost_logger::cost_artifact_stem;
use crate::log::parquet_writer::StreamingParquetWriter;

const STREAM_FLUSH_ROWS: usize = 8_192;
const CHANNEL_CAP: usize = 64;

/// One copy-engine move.
#[derive(Clone, Copy, Debug)]
pub struct TpCopyEntry {
    pub worker_id: u16,
    /// `gather`, `hit_pull` or `scatter`.
    pub kind: &'static str,
    pub request_id: u32,
    /// The rank the move serves: the owner, or the prompt's lane for a pull.
    pub partition_id: u16,
    /// Bytes the busiest rank sends or receives.
    pub bytes: u64,
    /// When the move was queued, started (after the queue ahead) and landed.
    pub queued_ms: f64,
    pub start_ms: f64,
    pub land_ms: f64,
}

pub fn tp_copy_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("pool_tag", DataType::Utf8, false),
        Field::new("worker_id", DataType::UInt16, false),
        Field::new("kind", DataType::Utf8, false),
        Field::new("request_id", DataType::UInt32, false),
        Field::new("partition_id", DataType::UInt16, false),
        Field::new("bytes", DataType::UInt64, false),
        Field::new("queued_ms", DataType::Float64, false),
        Field::new("start_ms", DataType::Float64, false),
        Field::new("land_ms", DataType::Float64, false),
    ]))
}

fn to_record_batch(pool_tag: &str, rows: &[TpCopyEntry]) -> Result<RecordBatch> {
    macro_rules! col {
        ($array:ident, $field:ident) => {
            Arc::new($array::from(
                rows.iter().map(|row| row.$field).collect::<Vec<_>>(),
            ))
        };
    }
    Ok(RecordBatch::try_new(
        tp_copy_schema(),
        vec![
            Arc::new(StringArray::from(vec![pool_tag; rows.len()])),
            col!(UInt16Array, worker_id),
            col!(StringArray, kind),
            col!(UInt32Array, request_id),
            col!(UInt16Array, partition_id),
            col!(UInt64Array, bytes),
            col!(Float64Array, queued_ms),
            col!(Float64Array, start_ms),
            col!(Float64Array, land_ms),
        ],
    )?)
}

/// Sim-thread handle of one worker's copy stream. Failures warn and stop
/// logging; they never alter the simulation.
pub struct TpCopyLogger {
    tx: Option<SyncSender<Vec<TpCopyEntry>>>,
    handle: Option<JoinHandle<Result<()>>>,
    rows: Vec<TpCopyEntry>,
    closed: bool,
    worker_id: u16,
}

impl TpCopyLogger {
    pub fn open_opt(
        log_dir: Option<&Path>,
        pool_tag: &'static str,
        worker_id: WorkerId,
    ) -> Option<Self> {
        let directory = log_dir?;
        match Self::open(directory, pool_tag, worker_id) {
            Ok(logger) => Some(logger),
            Err(error) => {
                tracing::warn!("tp_copy disabled: failed to open writer: {error:#}");
                None
            }
        }
    }

    pub fn open(log_dir: &Path, pool_tag: &'static str, worker_id: WorkerId) -> Result<Self> {
        let directory = log_dir.join("raw").join("tp_copy");
        std::fs::create_dir_all(&directory)?;
        let path = directory.join(format!(
            "{}.parquet",
            cost_artifact_stem(pool_tag, worker_id)
        ));
        let _ = std::fs::remove_file(&path);
        let mut writer = StreamingParquetWriter::new(path, tp_copy_schema());
        let (tx, rx) = sync_channel::<Vec<TpCopyEntry>>(CHANNEL_CAP);
        let handle = std::thread::Builder::new()
            .name("vibesim-tp-copy-logger".to_string())
            .spawn(move || -> Result<()> {
                for rows in rx {
                    writer.write(&to_record_batch(pool_tag, &rows)?)?;
                }
                writer.close()?;
                Ok(())
            })?;
        Ok(Self {
            tx: Some(tx),
            handle: Some(handle),
            rows: Vec::new(),
            closed: false,
            worker_id: worker_id.0,
        })
    }

    /// Record `entry` as this worker's (its `worker_id` is overwritten).
    pub fn record(&mut self, mut entry: TpCopyEntry) {
        if self.closed {
            return;
        }
        entry.worker_id = self.worker_id;
        self.rows.push(entry);
        if self.rows.len() >= STREAM_FLUSH_ROWS {
            let rows = std::mem::take(&mut self.rows);
            self.send(rows);
        }
    }

    fn send(&mut self, rows: Vec<TpCopyEntry>) {
        let sent = self.tx.as_ref().is_some_and(|tx| tx.send(rows).is_ok());
        if !sent {
            let error = self.join_writer().err();
            tracing::warn!("tp_copy writer stopped: {error:?}");
            self.closed = true;
        }
    }

    fn join_writer(&mut self) -> Result<()> {
        drop(self.tx.take());
        match self.handle.take() {
            Some(handle) => handle
                .join()
                .map_err(|_| anyhow!("tp-copy writer thread panicked"))?,
            None => Ok(()),
        }
    }

    pub fn flush_all(&mut self) -> Result<()> {
        if self.closed {
            return Ok(());
        }
        if !self.rows.is_empty() {
            let rows = std::mem::take(&mut self.rows);
            self.send(rows);
        }
        self.closed = true;
        self.join_writer()
    }
}

impl Drop for TpCopyLogger {
    fn drop(&mut self) {
        if let Err(error) = self.flush_all() {
            tracing::warn!("tp_copy flush failed: {error:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    #[test]
    fn writes_one_row_per_move() {
        let directory = tempfile::tempdir().unwrap();
        let mut logger = TpCopyLogger::open(directory.path(), "main", WorkerId(0)).unwrap();
        logger.record(TpCopyEntry {
            worker_id: 0,
            kind: "scatter",
            request_id: 3,
            partition_id: 2,
            bytes: 1024,
            queued_ms: 1.0,
            start_ms: 1.5,
            land_ms: 2.0,
        });
        logger.flush_all().unwrap();
        let path = directory.path().join("raw/tp_copy/worker_main_0.parquet");
        let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let total: usize = reader.map(|batch| batch.unwrap().num_rows()).sum();
        assert_eq!(total, 1);
    }
}
