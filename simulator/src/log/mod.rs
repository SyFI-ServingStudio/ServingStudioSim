//! Cross-layer logging — Arrow schemas (`schemas`), the streaming parquet writer
//! (`parquet_writer`), per-table row types + Arrow conversions (`rows`), and the
//! `LoggerSession` row-buffer / flush / Drop lifecycle (`session`).
//!
//! Shape follows `ref/moesim-rs/src/logging/{parquet_writer.rs,mod.rs}`: each
//! stream buffers rows and flushes a `RecordBatch` once it reaches
//! `STREAM_FLUSH_ROWS`; `flush_all` (also on `Drop`) force-flushes and closes.
//! L7 owns the per-request tables (`request_state` / `request_slo`), while L5
//! workers own per-worker `cost_log` streams (via `CostLogger`) and per-worker
//! KV observation streams (`KvSampler` plus `PrefixCacheLogger`), the opt-in
//! `PrefillDelayerLogger`, and the run's single shared
//! `GpuCluster` owns the `gpu_cluster` stream (via `NetworkLogger`). `network_event`
//! still has a schema but no writer is wired yet.

pub mod cost_logger;
pub mod kv_cache;
pub mod kv_sampler;
pub mod network_logger;
pub mod parquet_writer;
pub mod prefill_delayer_logger;
pub mod prefix_cache_logger;
pub mod rows;
pub mod run_meta;
pub mod schemas;
pub mod session;
pub mod tp_copy_logger;

pub use cost_logger::{cost_log_failures, remove_stale_cost_artifacts, CostLogPolicy, CostLogger};
pub use kv_cache::{kv_cache_document, kv_cache_text, write_kv_cache};
pub use kv_sampler::{KvSampler, KvSubmit};
pub use network_logger::NetworkLogger;
pub use parquet_writer::StreamingParquetWriter;
pub use prefill_delayer_logger::{
    PrefillDelayerLogger, PrefillDelayerPassEntry, PrefillDelayerRankEntry,
    PrefillDelayerRequestEntry,
};
pub use prefix_cache_logger::{
    PrefixCacheActivation, PrefixCacheEvent, PrefixCacheEventKind, PrefixCacheEvictionReason,
    PrefixCacheLogger, PrefixCacheRetentionReason, HBM_TIER,
};
pub use rows::{
    CostLogEntry, GpuClusterEntry, GroupInputLog, KvSnapshotEntry, PrefixCacheEventEntry,
    RequestSloEntry, RequestStateEntry,
};
pub use run_meta::write_run_meta;
pub use schemas::{
    cost_log_envelope_schema, cost_log_schema, gpu_cluster_schema, kv_snapshot_schema,
    network_event_schema, prefix_cache_event_schema, request_slo_schema, request_state_schema,
    ALL_STREAMS,
};
pub use session::LoggerSession;
pub use tp_copy_logger::{TpCopyEntry, TpCopyLogger};
