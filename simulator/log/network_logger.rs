//! `NetworkLogger` — the `gpu_cluster` stream: one row per transfer between
//! workers. The run's single shared [`GpuCluster`](crate::worker::gpu_cluster::GpuCluster)
//! owns it, so the whole run writes one `raw/gpu_cluster.parquet`.

use std::path::Path;

use crate::log::parquet_writer::StreamingParquetWriter;
use crate::log::rows::{gpu_cluster_to_record_batch, GpuClusterEntry};
use crate::log::schemas::gpu_cluster_schema;
use crate::log::stream::RowStream;

pub struct NetworkLogger {
    rows: RowStream<GpuClusterEntry>,
}

impl NetworkLogger {
    pub fn open(log_dir: &Path) -> Self {
        let path = log_dir.join("raw").join("gpu_cluster.parquet");
        // The net log streams millions of rows whose string columns (`src/dst_pool_tag`,
        // `kind`, always-empty `tag`) have a handful of distinct values. Dictionary
        // interning AND per-column min/max statistics both `memcmp` every cell — the two
        // dominant costs on this single writer thread, enough to backpressure the (now
        // fast) sim thread. Neither is read back for the net log, and PLAIN + ZSTD encodes
        // far cheaper while compressing the repetition just as well, so disable both.
        let parquet = StreamingParquetWriter::new(path, gpu_cluster_schema())
            .with_dictionary_enabled(false)
            .with_statistics_enabled(false);
        Self {
            rows: RowStream::open(parquet, gpu_cluster_to_record_batch),
        }
    }

    pub fn record(&mut self, entry: GpuClusterEntry) {
        self.rows.record(entry);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::fs::File;

    use arrow_array::{StringArray, UInt16Array};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use tempfile::tempdir;

    #[test]
    fn writes_gpu_cluster_parquet_with_both_endpoints() {
        let dir = tempdir().unwrap();
        let mut logger = NetworkLogger::open(dir.path());
        logger.record(GpuClusterEntry {
            net_start_ms: 5.0,
            net_end_ms: 9.0,
            src_pool_tag: "prefill",
            src_worker_id: 2,
            dst_pool_tag: "decode",
            dst_worker_id: 7,
            send_gid: 3,
            recv_gid: 11,
            send_count: 8,
            recv_count: 2,
            bytes: 4_000_000,
            kind: "pd_kv_pull",
            tag: "req=42".to_string(),
            send_end_ms: 9.0,
            fabric: "infiniband",
            solo_ms: 1.0,
        });
        drop(logger);

        let path = dir.path().join("raw/gpu_cluster.parquet");
        assert!(path.exists());
        let mut reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&path).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let batch = reader.next().unwrap().unwrap();
        assert_eq!(batch.num_rows(), 1);
        // Both endpoints' worker identity round-trip (src at cols 2/3, dst at 4/5).
        let src_pool = batch
            .column(2)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(src_pool.value(0), "prefill");
        let dst_pool = batch
            .column(4)
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(dst_pool.value(0), "decode");
        let dst_worker = batch
            .column(5)
            .as_any()
            .downcast_ref::<UInt16Array>()
            .unwrap();
        assert_eq!(dst_worker.value(0), 7);
        // send_count / recv_count round-trip (the two appended UInt16 columns).
        let send_count = batch
            .column_by_name("send_count")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt16Array>()
            .unwrap();
        assert_eq!(send_count.value(0), 8);
        let recv_count = batch
            .column_by_name("recv_count")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt16Array>()
            .unwrap();
        assert_eq!(recv_count.value(0), 2);
        let fabric = batch
            .column_by_name("fabric")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        assert_eq!(fabric.value(0), "infiniband");
    }
}
