//! `LoggerSession` — the per-request streams, `request_state` and `request_slo`.

use std::path::Path;

use crate::log::parquet_writer::StreamingParquetWriter;
use crate::log::rows::{
    slo_to_record_batch, state_to_record_batch, RequestSloEntry, RequestStateEntry,
};
use crate::log::schemas::{request_slo_schema, request_state_schema};
use crate::log::stream::RowStream;

pub struct LoggerSession {
    state: RowStream<RequestStateEntry>,
    slo: RowStream<RequestSloEntry>,
}

impl LoggerSession {
    /// Open `<log_dir>/raw/{request_state,request_slo}.parquet`.
    /// `log_output_token_times` controls whether the per-token
    /// `output_token_times` array column is written (the derived SLO scalars are
    /// written either way). `log_stage_transitions` likewise gates the
    /// per-request stage-transition list columns.
    pub fn open(log_dir: &Path, log_output_token_times: bool, log_stage_transitions: bool) -> Self {
        let raw = log_dir.join("raw");
        Self {
            state: RowStream::open(
                StreamingParquetWriter::new(
                    raw.join("request_state.parquet"),
                    request_state_schema(),
                ),
                state_to_record_batch,
            ),
            slo: RowStream::open(
                StreamingParquetWriter::new(raw.join("request_slo.parquet"), request_slo_schema()),
                move |rows: &[RequestSloEntry]| {
                    slo_to_record_batch(rows, log_output_token_times, log_stage_transitions)
                },
            ),
        }
    }

    pub fn record_request_state(&mut self, entry: RequestStateEntry) {
        self.state.record(entry);
    }

    pub fn record_request_slo(&mut self, entry: RequestSloEntry) {
        self.slo.record(entry);
    }

    /// Write the buffered rows and close both files. Later calls do nothing.
    pub fn close(&mut self) {
        self.state.close();
        self.slo.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::log::rows::RequestSloEntry;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::fs::File;

    fn slo_entry(id: u32, times: Vec<f32>) -> RequestSloEntry {
        let num = times.len() as u32;
        let finish = times.last().copied();
        RequestSloEntry {
            request_id: id,
            logging_time_ms: 100.0,
            completed: true,
            arrival_time_ms: 0.0,
            declared_ttft_slo_ms: None,
            declared_tpot_slo_ms: None,
            declared_e2e_slo_ms: None,
            output_token_times_ms: times,
            ttft_ms: Some(1.0),
            num_output_tokens: num,
            tpot_mean_ms: None,
            finish_decode_time_ms: finish,
            prefill_processed: 0,
            stage_times_ms: Vec::new(),
            stage_codes: Vec::new(),
            stage_pool_ids: Vec::new(),
            stage_worker_ids: Vec::new(),
            declared_prefix_tokens: 0,
            prefix_cache_hit_tokens: Some(0),
            fresh_prompt_tokens: 0,
            target_output_tokens: 0,
            retraction_count: 0,
            reprocessed_prefill_output_tokens_before: Vec::new(),
            reprocessed_prefill_prefix_hit_tokens: Vec::new(),
            reprocessed_prefill_processed_tokens: Vec::new(),
            reprocessed_prefill_completed: Vec::new(),
            speculative_progress: None,
        }
    }

    #[test]
    fn logger_session_writes_both_parquets() {
        let dir = tempfile::tempdir().unwrap();
        {
            let mut log = LoggerSession::open(dir.path(), true, false);
            log.record_request_slo(slo_entry(0, vec![1.0, 2.0]));
        }
        let slo_path = dir.path().join("raw/request_slo.parquet");
        assert!(slo_path.exists());
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(&slo_path).unwrap())
            .unwrap()
            .build()
            .unwrap();
        let rows: usize = reader.map(|b| b.unwrap().num_rows()).sum();
        assert_eq!(rows, 1);
        // request_state had no rows → no file written.
        assert!(!dir.path().join("raw/request_state.parquet").exists());
    }
}
