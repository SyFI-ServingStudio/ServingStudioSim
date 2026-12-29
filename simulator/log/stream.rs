//! What every log stream shares: a background thread that encodes and writes the
//! parquet, a bounded channel to it, and one rule for a write that fails.
//!
//! The sim thread only fills chunks; the writer thread converts them to Arrow,
//! compresses and writes. The channel is bounded, so a slow writer stalls the sim
//! thread instead of growing memory without limit.
//!
//! A failed write never stops the sim, and never passes unnoticed either: the
//! partial parquet is deleted, and the run driver fails the run once every stream
//! is closed ([`take_log_failures`]). The failure is kept in memory, since a disk
//! that refuses the log may refuse a note about it too.
//! A log directory that cannot be written at all panics when the stream opens.

use std::path::{Path, PathBuf};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender, TrySendError};
use std::sync::Mutex;
use std::thread::JoinHandle;

use anyhow::{anyhow, ensure, Context, Result};
use arrow_array::RecordBatch;
use common::WorkerId;

use crate::log::parquet_writer::StreamingParquetWriter;
use crate::log::schemas::ALL_STREAMS;
use crate::sim::RunSummary;

/// The streams of this process that failed: parquet path and error.
static FAILURES: Mutex<Vec<(PathBuf, String)>> = Mutex::new(Vec::new());

/// `raw/<this>/` holds each worker's cost manifest.
pub(crate) const COST_MANIFEST_DIR: &str = "cost_manifest";
/// What the name of every per-worker file starts with.
const WORKER_FILE_PREFIX: &str = "worker_";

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
    /// and closes the file. A stream that gets no row leaves no parquet.
    pub fn spawn(
        parquet_path: PathBuf,
        chunks_in_flight: usize,
        write: impl FnOnce(Receiver<C>) -> Result<()> + Send + 'static,
    ) -> Self {
        let (tx, rx) = sync_channel(chunks_in_flight);
        let opened = (|| -> Result<_> {
            std::fs::create_dir_all(parquet_path.parent().expect("a stream has a directory"))?;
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
            let mut error = format!("{error:#}");
            // The partial file has no footer, or holds only some of the rows.
            if let Err(e) = remove_file_if_present(&self.parquet_path) {
                error.push_str(&format!(" (and the partial file stays: {e:#})"));
            }
            tracing::error!("log {} failed: {error}", self.parquet_path.display());
            FAILURES
                .lock()
                .expect("no holder of the lock panics")
                .push((self.parquet_path.clone(), error));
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
    format!("{WORKER_FILE_PREFIX}{}_{}", pool_tag, worker_id.0)
}

/// Remove what an earlier run left in `log_dir`: its summary, each stream's
/// parquet or per-worker parquets, and the cost manifests. A run calls it before
/// it opens a stream; otherwise the files of a worker or stream it does not have
/// would be read as its own. Any other file stays. A linked directory is refused
/// before anything is removed, since what it holds may belong to something else.
pub fn clear_previous_run(log_dir: &Path) -> Result<()> {
    let raw = log_dir.join("raw");
    // The summary says the logs are complete, so it goes before them.
    let mut files = vec![RunSummary::path(log_dir)];
    if is_own_dir(&raw)? {
        for stream in ALL_STREAMS {
            files.push(raw.join(format!("{stream}.parquet")));
            files.extend(worker_files(&raw.join(stream), "parquet")?);
        }
        files.extend(worker_files(&raw.join(COST_MANIFEST_DIR), "json")?);
    }
    files
        .iter()
        .try_for_each(|path| remove_file_if_present(path))
}

/// The `worker_<pool_tag>_<id>.<extension>` files of `dir`; none if it does not exist.
fn worker_files(dir: &Path, extension: &str) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    if !is_own_dir(dir)? {
        return Ok(files);
    }
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let of_a_worker = path
            .file_stem()
            .is_some_and(|stem| is_worker_stem(&stem.to_string_lossy()));
        if of_a_worker && path.extension().is_some_and(|e| e == extension) {
            files.push(path);
        }
    }
    Ok(files)
}

/// Whether [`worker_stem`] makes `stem`: `worker_<pool_tag>_<id>`.
fn is_worker_stem(stem: &str) -> bool {
    stem.strip_prefix(WORKER_FILE_PREFIX)
        .and_then(|rest| rest.rsplit_once('_'))
        .is_some_and(|(_, id)| id.parse::<u16>().is_ok())
}

/// Whether `path` is a directory; an error if it is a link.
fn is_own_dir(path: &Path) -> Result<bool> {
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| path.display().to_string()),
        Ok(meta) => {
            ensure!(
                !meta.is_symlink(),
                "{} is a link: an earlier run's logs in it are not cleared; use another log_dir",
                path.display()
            );
            Ok(meta.is_dir())
        }
    }
}

/// Remove the file (or link) at `path`. A directory there stays.
fn remove_file_if_present(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Ok(meta) if meta.is_dir() => return Ok(()),
        _ => {}
    }
    std::fs::remove_file(path).with_context(|| format!("removing {}", path.display()))
}

/// The log streams of the run in `log_dir` that failed, as
/// `"<stream path under raw/>: <error>"`, each reported once. Asked after every
/// stream is closed; a non-empty list means the run's logs are incomplete and the
/// run has failed.
pub fn take_log_failures(log_dir: &Path) -> Vec<String> {
    let raw = log_dir.join("raw");
    let mut all = FAILURES.lock().expect("no holder of the lock panics");
    let (ours, others) = all
        .drain(..)
        .partition::<Vec<_>, _>(|(path, _)| path.starts_with(&raw));
    *all = others;
    drop(all);
    let mut failures: Vec<String> = ours
        .into_iter()
        .map(|(path, error)| {
            let stream = path
                .strip_prefix(&raw)
                .expect("under raw/")
                .with_extension("");
            format!("{}: {error}", stream.display())
        })
        .collect();
    failures.sort();
    failures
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

        let failures = take_log_failures(dir.path());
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
        assert_eq!(take_log_failures(dir.path()).len(), 1);
    }

    /// A log directory gone mid-run refuses the parquet and anything written about it.
    #[test]
    fn a_failure_is_reported_when_nothing_can_be_written() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("raw/kv_snapshot/worker_main_0.parquet");
        let mut stream = open_numbers(path);
        std::fs::remove_dir_all(dir.path().join("raw")).unwrap();
        std::fs::write(dir.path().join("raw"), b"not a directory").unwrap();
        stream.record(1);
        drop(stream);

        assert_eq!(take_log_failures(dir.path()).len(), 1);
        assert!(take_log_failures(dir.path()).is_empty());
    }

    fn write(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"stale").unwrap();
        path
    }

    #[test]
    fn clearing_removes_logs_and_nothing_else() {
        let dir = tempfile::tempdir().unwrap();
        clear_previous_run(dir.path()).unwrap();
        let logs = [
            "summary.json",
            "raw/request_slo.parquet",
            "raw/cost_log/worker_main_7.parquet",
            "raw/cost_manifest/worker_main_7.json",
        ]
        .map(|name| write(dir.path(), name));
        let kept = [
            "table.parquet",
            "raw/params.json",
            "raw/table.parquet",
            "raw/cost_log/table.parquet",
            "raw/cost_manifest/table.json",
            "raw/cost_manifest/worker_notes.json",
            "raw/other/worker_main_7.parquet",
        ]
        .map(|name| write(dir.path(), name));

        clear_previous_run(dir.path()).unwrap();
        assert!(logs.iter().all(|path| !path.exists()));
        assert!(kept.iter().all(|path| path.exists()));
    }

    #[test]
    fn clearing_never_follows_a_link() {
        let elsewhere = tempfile::tempdir().unwrap();
        let outside = [
            "request_slo.parquet",
            "cost_log/worker_main_7.parquet",
            "cost_manifest/worker_main_7.json",
        ]
        .map(|name| write(elsewhere.path(), name));
        let link = |to: &Path, at: PathBuf| {
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(to, at).unwrap();
        };

        for name in ["raw", "raw/cost_log", "raw/cost_manifest"] {
            let dir = tempfile::tempdir().unwrap();
            let to = elsewhere
                .path()
                .join(name.trim_start_matches("raw").trim_start_matches('/'));
            link(&to, dir.path().join(name));
            let summary = write(dir.path(), "summary.json");
            let error = clear_previous_run(dir.path()).unwrap_err().to_string();
            assert!(error.contains("is a link"), "{error}");
            assert!(summary.exists());
        }
        // A linked file is only unlinked.
        let dir = tempfile::tempdir().unwrap();
        link(&outside[0], dir.path().join("raw/request_slo.parquet"));
        clear_previous_run(dir.path()).unwrap();
        assert!(!dir.path().join("raw/request_slo.parquet").exists());
        assert!(outside.iter().all(|path| path.exists()));
    }
}
