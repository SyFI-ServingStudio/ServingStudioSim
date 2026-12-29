//! What every log stream shares: a background thread that encodes and writes the
//! parquet, a bounded channel to it, and one rule for a write that fails.
//!
//! The sim thread only fills chunks; the writer thread converts them to Arrow,
//! compresses and writes. The channel is bounded, so a slow writer stalls the sim
//! thread instead of growing memory without limit.
//!
//! A failed write never stops the sim, and never passes unnoticed either: the
//! partial parquet is deleted, an `.error` marker is left in its place, and the
//! run driver fails the run once every stream is closed ([`log_failures`]).
//! A log directory that cannot be written at all panics when the stream opens.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::thread::JoinHandle;

use anyhow::{anyhow, Result};
use arrow_array::RecordBatch;
use common::WorkerId;

use crate::log::parquet_writer::StreamingParquetWriter;

/// Extension of the marker a failed stream leaves where its parquet was.
const FAILURE_MARKER_EXTENSION: &str = "error";

/// Rows a [`RowStream`] buffers before it hands them to its writer thread.
pub(crate) const ROWS_PER_CHUNK: usize = 8_192;
/// Chunks a [`RowStream`] queues before the sim thread blocks.
const ROW_CHUNKS_IN_FLIGHT: usize = 64;

/// One stream's writer thread and the channel that feeds it chunks of type `C`.
/// Dropping it closes the channel and waits for the file.
pub(crate) struct BackgroundWriter<C> {
    /// `None` once the stream is closed or has failed; later chunks are dropped.
    tx: Option<SyncSender<C>>,
    handle: Option<JoinHandle<Result<()>>>,
    parquet_path: PathBuf,
    backpressure_warned: bool,
}

impl<C: Send + 'static> BackgroundWriter<C> {
    /// Run `write` on a new thread. It drains the receiver into `parquet_path`
    /// and closes the file. What an earlier run left at that path is removed, so
    /// a run that writes no row leaves no parquet.
    pub fn spawn(
        parquet_path: PathBuf,
        chunks_in_flight: usize,
        write: impl FnOnce(Receiver<C>) -> Result<()> + Send + 'static,
    ) -> Self {
        let (tx, rx) = sync_channel(chunks_in_flight);
        let opened = (|| -> Result<_> {
            std::fs::create_dir_all(parquet_path.parent().expect("a stream has a directory"))?;
            remove_stream(&parquet_path)?;
            Ok(std::thread::Builder::new()
                .name("vibesim-log".to_string())
                .spawn(move || write(rx))?)
        })();
        let handle = opened
            .unwrap_or_else(|e| panic!("cannot open the log {}: {e:#}", parquet_path.display()));
        Self {
            tx: Some(tx),
            handle: Some(handle),
            parquet_path,
            backpressure_warned: false,
        }
    }

    pub fn send(&mut self, chunk: C) {
        if let Some(chunk) = self.try_send(chunk) {
            self.send_blocking(chunk);
        }
    }

    /// Queue `chunk`, or hand it back when the writer is behind.
    pub fn try_send(&mut self, chunk: C) -> Option<C> {
        match self.tx.as_ref()?.try_send(chunk) {
            Ok(()) => None,
            Err(TrySendError::Full(chunk)) => {
                if !self.backpressure_warned {
                    self.backpressure_warned = true;
                    tracing::warn!(
                        "log {}: the sim thread is waiting for the writer (warned once)",
                        self.parquet_path.display()
                    );
                }
                Some(chunk)
            }
            Err(TrySendError::Disconnected(_)) => {
                self.close();
                None
            }
        }
    }

    /// Queue `chunk`, waiting for the writer to free a place.
    pub fn send_blocking(&mut self, chunk: C) {
        let Some(tx) = self.tx.as_ref() else {
            return;
        };
        if tx.send(chunk).is_err() {
            self.close();
        }
    }
}

impl<C> BackgroundWriter<C> {
    /// Close the channel, wait for the file, and record a failure. Later calls
    /// do nothing.
    pub fn close(&mut self) {
        drop(self.tx.take());
        let Some(handle) = self.handle.take() else {
            return;
        };
        let written = handle.join().unwrap_or_else(|payload| {
            let message = payload
                .downcast_ref::<&str>()
                .map(|s| s.to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            Err(anyhow!("the writer thread panicked: {message}"))
        });
        if let Err(error) = written {
            let path = self.parquet_path.display();
            tracing::error!("log {path} failed, file removed: {error:#}");
            // The partial file has no footer, or holds only some of the rows.
            let _ = std::fs::remove_file(&self.parquet_path);
            if let Err(e) = std::fs::write(failure_marker(&self.parquet_path), format!("{error:#}\n"))
            {
                tracing::error!("log {path}: its failure marker could not be written: {e}");
            }
        }
    }
}

impl<C> Drop for BackgroundWriter<C> {
    fn drop(&mut self) {
        self.close();
    }
}

/// A stream recorded one row at a time.
pub(crate) struct RowStream<R: Send + 'static> {
    buf: Vec<R>,
    writer: BackgroundWriter<Vec<R>>,
}

impl<R: Send + 'static> RowStream<R> {
    pub fn open(
        mut parquet: StreamingParquetWriter,
        to_batch: impl Fn(&[R]) -> Result<RecordBatch> + Send + 'static,
    ) -> Self {
        let path = parquet.path().to_path_buf();
        Self {
            buf: Vec::with_capacity(ROWS_PER_CHUNK),
            writer: BackgroundWriter::spawn(path, ROW_CHUNKS_IN_FLIGHT, move |rx: Receiver<Vec<R>>| {
                for rows in rx {
                    parquet.write(&to_batch(&rows)?)?;
                }
                parquet.close()?;
                Ok(())
            }),
        }
    }

    pub fn record(&mut self, row: R) {
        self.buf.push(row);
        if self.buf.len() >= ROWS_PER_CHUNK {
            let rows = std::mem::replace(&mut self.buf, Vec::with_capacity(ROWS_PER_CHUNK));
            self.writer.send(rows);
        }
    }

    /// Write the buffered rows and close the file. Later calls do nothing.
    pub fn close(&mut self) {
        if !self.buf.is_empty() {
            self.writer.send(std::mem::take(&mut self.buf));
        }
        self.writer.close();
    }
}

impl<R: Send + 'static> Drop for RowStream<R> {
    fn drop(&mut self) {
        self.close();
    }
}

/// `<log_dir>/raw/<stream>/worker_<pool_tag>_<id>.parquet`. One file per worker:
/// workers writing one shared file would overwrite each other's rows. The pool
/// tag tells apart pools whose `WorkerId`s both start at 0.
pub(crate) fn worker_parquet(
    log_dir: &Path,
    stream: &str,
    pool_tag: &str,
    worker_id: WorkerId,
) -> PathBuf {
    let stem = worker_stem(pool_tag, worker_id);
    log_dir.join("raw").join(stream).join(format!("{stem}.parquet"))
}

pub(crate) fn worker_stem(pool_tag: &str, worker_id: WorkerId) -> String {
    assert!(
        !pool_tag.contains(['/', '\\']),
        "pool_tag must be path-segment safe"
    );
    format!("worker_{}_{}", pool_tag, worker_id.0)
}

fn failure_marker(parquet_path: &Path) -> PathBuf {
    parquet_path.with_extension(FAILURE_MARKER_EXTENSION)
}

/// Remove a stream's parquet and failure marker, if an earlier run left them.
pub(crate) fn remove_stream(parquet_path: &Path) -> std::io::Result<()> {
    remove_file_if_present(parquet_path)?;
    remove_file_if_present(&failure_marker(parquet_path))
}

pub(crate) fn remove_file_if_present(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// The log streams of the run in `log_dir` that failed, as
/// `"<stream path under raw/>: <error>"`. Read after every stream is closed; a
/// non-empty list means the run's logs are incomplete and the run has failed.
pub fn log_failures(log_dir: &Path) -> Result<Vec<String>> {
    let raw = log_dir.join("raw");
    let mut failures = Vec::new();
    let mut dirs = vec![raw.clone()];
    while let Some(dir) = dirs.pop() {
        if !dir.is_dir() {
            continue;
        }
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|e| e == FAILURE_MARKER_EXTENSION) {
                let error = std::fs::read_to_string(&path)?;
                let stream = path.strip_prefix(&raw)?.with_extension("");
                failures.push(format!("{}: {}", stream.display(), error.trim()));
            }
        }
    }
    failures.sort();
    Ok(failures)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use arrow_array::{ArrayRef, UInt64Array};
    use arrow_schema::{DataType, Field, Schema};

    fn open_numbers(path: PathBuf) -> RowStream<u64> {
        let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::UInt64, false)]));
        let parquet = StreamingParquetWriter::new(path, schema.clone());
        RowStream::open(parquet, move |rows| {
            let column: ArrayRef = Arc::new(UInt64Array::from(rows.to_vec()));
            Ok(RecordBatch::try_new(schema.clone(), vec![column])?)
        })
    }

    /// The rows still buffered when a stream is dropped are the ones whose failure
    /// nobody is left to return an error to.
    #[test]
    fn a_failure_while_closing_is_recorded() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("raw/kv_snapshot/worker_main_0.parquet");
        let mut stream = open_numbers(path.clone());
        // A directory where the parquet goes: creating the file fails.
        std::fs::create_dir(&path).unwrap();
        stream.record(1);
        drop(stream);

        let failures = log_failures(dir.path()).unwrap();
        assert_eq!(failures.len(), 1, "{failures:?}");
        assert!(failures[0].starts_with("kv_snapshot/worker_main_0: "), "{failures:?}");
    }

    #[test]
    fn rows_after_a_failure_are_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("raw/numbers.parquet");
        let mut stream = open_numbers(path.clone());
        std::fs::create_dir(&path).unwrap();
        for n in 0..(ROWS_PER_CHUNK * (ROW_CHUNKS_IN_FLIGHT + 3)) as u64 {
            stream.record(n);
        }
        drop(stream);
        assert_eq!(log_failures(dir.path()).unwrap().len(), 1);
    }

    #[test]
    fn opening_a_stream_removes_the_previous_runs_files() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("raw/numbers.parquet");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"stale").unwrap();
        std::fs::write(failure_marker(&path), b"stale").unwrap();

        // No row, so no parquet.
        drop(open_numbers(path.clone()));
        assert!(!path.exists());
        assert!(log_failures(dir.path()).unwrap().is_empty());
    }
}
