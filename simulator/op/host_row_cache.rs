//! K/V rows kept in host memory with a buffer per request on the GPU (SGLang HiSparse, [`crate::hisparse`]) → L1 `host_row_cache_admit`
//! and `host_row_cache_copy`.
//!
//! A layer that selects its own rows runs the admission: it gives the missing rows slots and loads them. A layer that reuses the selection
//! has the same rows missing and only copies its own K/V for them.

use kernel::bridge::DType;
use kernel::kernels::{
    HostRowCacheAdmitKernelConfig, HostRowCacheAdmitKernelInput, HostRowCacheAdmitSpec, HostRowCacheCopyKernelConfig, HostRowCacheCopyKernelInput,
    HostRowCacheCopySpec,
};
use kernel::Dim;
use language::batch::{BatchStep, IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};

use crate::hisparse::HisparseConfig;
use crate::SingleKernelOp;

/// The buffer of one layer: a row is what one selection names, one token or a block of them.
#[derive(Clone, Debug)]
pub struct HostRowCache {
    pub config: HisparseConfig,
    pub tokens_per_row: u32,
    pub row_bytes: u32,
    /// Rows one query row selects.
    pub top_k: u32,
    /// Query rows of a decode request in one step.
    pub query_rows: u32,
    /// The named batch, inside the one the ops run on, whose decode requests read their K/V through the buffer.
    pub readers: &'static str,
}

impl HostRowCache {
    /// Requests that can miss, and the rows they miss in one layer.
    fn missing(&self, batch: &IterationBatch) -> (u32, u32) {
        let readers = batch.find_at_path(&[BatchStep::Named(self.readers)]).unwrap_or_else(|| panic!("the batch has no {}", self.readers));
        let missing = self.config.missing(readers.decode_requests.iter().map(|request| request.kv_len), self.query_rows);
        (missing.requests, (missing.tokens / f64::from(self.tokens_per_row)).ceil() as u32)
    }

    /// One layer's buffer, `values` K/V values of a byte per token.
    pub fn buffer(&self, name: &str, values: Dim) -> Tensor {
        let tokens = Dim::param("hisparse_buffer_tokens", self.config.buffer_tokens);
        dsl::request_state(name, vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(tokens), Extent::Fixed(values)], DType::Fp8E4m3)
    }
}

/// Loads the selected rows the buffer misses; `selected` is the layer's own selection. Returns the list
/// of missing rows that the layers reusing the selection copy: two int32 per selected row at most.
pub fn host_row_cache_admit(name: &str, cache: &HostRowCache, selected: Tensor, buffer: Tensor) -> Tensor {
    let description = HostRowCacheAdmit {
        config: HostRowCacheAdmitKernelConfig {
            backends: Vec::new(), gpu_name: dsl::gpu_name(), query_rows: cache.query_rows, top_k: cache.top_k, row_bytes: cache.row_bytes,
        },
        cache: cache.clone(),
    };
    let missing = NewOutput {
        name: format!("{name}.missing_rows"),
        shape: vec![Extent::BatchRows(RowCountSource::DecodeRequests), Extent::Fixed(Dim::lit(2 * cache.query_rows * cache.top_k))],
        dtype: DType::Fp32,
    };
    dsl::record_op(name, Box::new(description), vec![selected], vec![missing], vec![buffer])[0]
}

/// Copies another layer's K/V for the rows an admission found missing.
pub fn host_row_cache_copy(name: &str, cache: &HostRowCache, missing: Tensor, buffer: Tensor) {
    let config = HostRowCacheCopyKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), row_bytes: cache.row_bytes };
    dsl::record_op(name, Box::new(HostRowCacheCopy { config, cache: cache.clone() }), vec![missing], vec![], vec![buffer]);
}

#[derive(Clone, Debug)]
struct HostRowCacheAdmit {
    config: HostRowCacheAdmitKernelConfig,
    cache: HostRowCache,
}

/// Both are launched whenever a request can miss: the engine does not know the count before the admission has run.
impl SingleKernelOp for HostRowCacheAdmit {
    type Spec = HostRowCacheAdmitSpec;

    fn config(&self) -> &HostRowCacheAdmitKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> HostRowCacheAdmitKernelInput {
        let (requests, missing_rows) = self.cache.missing(batch);
        HostRowCacheAdmitKernelInput { requests, missing_rows }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        self.cache.missing(batch).0 > 0
    }
}

#[derive(Clone, Debug)]
struct HostRowCacheCopy {
    config: HostRowCacheCopyKernelConfig,
    cache: HostRowCache,
}

impl SingleKernelOp for HostRowCacheCopy {
    type Spec = HostRowCacheCopySpec;

    fn config(&self) -> &HostRowCacheCopyKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> HostRowCacheCopyKernelInput {
        let (requests, missing_rows) = self.cache.missing(batch);
        HostRowCacheCopyKernelInput { requests, missing_rows }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        self.cache.missing(batch).0 > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hisparse::tests::config;
    use language::batch::DecodeRequest;

    /// Catches tokens priced as rows of a block cache, a fraction of a row dropped, or a context the buffer holds counted as a request.
    #[test]
    fn a_batch_misses_whole_rows_of_the_requests_longer_than_the_buffer() {
        let readers = IterationBatch { decode_requests: [100_000, 1_000, 60_000].map(DecodeRequest::single).into(), ..Default::default() };
        let batch = IterationBatch::default().with_named_batch("readers", readers);
        let cache = HostRowCache { config: config(), tokens_per_row: 1, row_bytes: 576, top_k: 2048, query_rows: 8, readers: "readers" };
        assert_eq!(cache.missing(&batch), (2, 1400));
        assert_eq!(HostRowCache { tokens_per_row: 16, ..cache }.missing(&batch), (2, 88));
    }
}
