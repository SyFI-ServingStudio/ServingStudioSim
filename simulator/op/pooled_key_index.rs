//! A token index whose key stands for several consecutive tokens, and that selects a fixed number of keys per query row:
//! - [`update_pooled_keys`] and [`write_pooled_keys`] keep the keys, in a verify and in a prefill → L1 `dsa_pooled_index_cache_update`,
//!   `dsa_pooled_index_cache_write`;
//! - [`pooled_key_logits_verify`] and [`pooled_key_logits_prefill`] score them → L1 `dsa_pooled_logits_decode`, `dsa_pooled_logits_prefill`;
//! - [`pooled_key_topk_verify`] and [`pooled_key_topk_prefill`] select → L1 `dsa_persistent_topk_decode`, `logits_topk_by_width`;
//! - [`expand_selected_pools`] turns the selection into the token slots sparse attention reads → L1 `dsa_pooled_topk_page_table`.
//!
//! A row only selects pools before its own; its own pool's tokens are added by the expansion. Query rows are those of
//! [`dsa_index_query_rope_hadamard_quant`](crate::dsa_index_query_rope_hadamard_quant). The caches are not DSL tensors.

use kernel::bridge::DType;
use kernel::kernels::{
    DsaPersistentTopkDecodeKernelConfig, DsaPersistentTopkDecodeRequests, DsaPersistentTopkDecodeSpec, DsaPooledIndexCacheUpdateKernelConfig,
    DsaPooledIndexCacheUpdateKernelInput, DsaPooledIndexCacheUpdateSpec, DsaPooledIndexCacheWriteKernelConfig, DsaPooledIndexCacheWriteKernelInput,
    DsaPooledIndexCacheWriteSpec, DsaPooledLogitsDecodeKernelConfig, DsaPooledLogitsDecodeRequests, DsaPooledLogitsDecodeSpec,
    DsaPooledLogitsPrefillKernelConfig, DsaPooledLogitsPrefillKernelInput, DsaPooledLogitsPrefillSpec, DsaPooledTopkPageTableKernelConfig,
    DsaPooledTopkPageTableKernelInput, DsaPooledTopkPageTableSpec, LogitsTopkByWidthKernel, LogitsTopkByWidthKernelConfig, LogitsTopkByWidthKernelInput,
    LogitsTopkByWidthSpec, SHARED_KEY_TILES_MIN_ROWS,
};
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge, Probe};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};

use crate::{sum_launches, BuiltOp, OpDescription, OpLaunches, SingleKernelOp};

/// Dtype of a stored key and of the query that scores it.
const KEY_DTYPE: DType = DType::Fp8E4m3;
const INDEX_DTYPE: &str = "int32";

/// The index's shape and how the engine keeps and scores it.
#[derive(Clone, Debug)]
pub struct PooledKeyIndex {
    pub heads: Dim,
    pub head_dim: Dim,
    pub tokens_per_pool: u32,
    /// Pools a row selects, its own not counted.
    pub selected_pools: u32,
    /// Token slots of a row after the expansion.
    pub expanded_tokens: u32,
    /// Tokens of one page of the key cache.
    pub page_tokens: u32,
    /// Raw keys kept per request, for pools that later steps complete.
    pub tail_ring: u32,
    /// Rows per request in a verify.
    pub verify_rows: u32,
    /// Longest context the model serves. It sizes the page tables and the verify's score rows.
    pub max_model_len: u32,
    /// Most bytes of scores one prefill launch writes.
    pub max_logits_bytes: u64,
    /// A prefill's score rows are a multiple of this many pools wide.
    pub logits_width_step: u32,
}

impl PooledKeyIndex {
    fn max_pools(&self) -> u32 {
        self.max_model_len / self.tokens_per_pool
    }

    /// Scores [rows, pools], as wide as the longest context's.
    fn logits_output(&self, name: &str, query: Tensor) -> NewOutput {
        NewOutput { name: format!("{name}.output"), shape: vec![query.shape()[0].clone(), Extent::Fixed(Dim::param("max_pools", self.max_pools()))], dtype: DType::Fp32 }
    }

    /// Selected pool ids [rows, selected_pools] (int32, held as fp32).
    fn selection_output(&self, name: &str, logits: Tensor) -> NewOutput {
        NewOutput { name: format!("{name}.output"), shape: vec![logits.shape()[0].clone(), Extent::Fixed(Dim::param("selected_pools", self.selected_pools))], dtype: DType::Fp32 }
    }

    /// Columns of a prefill's scores: the pools before the last row of its longest context, rounded up.
    fn prefill_width(&self, batch: &IterationBatch) -> u32 {
        let longest = batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| prefix + append).max().unwrap_or(1);
        (longest.saturating_sub(1) / self.tokens_per_pool).max(1).next_multiple_of(self.logits_width_step)
    }

    /// The selections of a prefill: its rows in slices whose scores fit `max_logits_bytes`. None when a row takes every pool.
    fn prefill_selections(&self, batch: &IterationBatch) -> Vec<LogitsTopkByWidthKernelInput> {
        let (width, rows) = (self.prefill_width(batch), batch.prefill_token_count());
        if width <= self.selected_pools {
            return Vec::new();
        }
        let row_bytes = u64::from(width) * u64::from(DType::Fp32.size_bytes());
        let slice = u32::try_from((self.max_logits_bytes / row_bytes).max(1)).unwrap_or(u32::MAX);
        (0..rows).step_by(slice as usize).map(|first| LogitsTopkByWidthKernelInput { num_rows: slice.min(rows - first), num_columns: width }).collect()
    }
}

// ───────────────────────── Keeping the keys ─────────────────────────

/// A verify's keys: normalizes the raw keys [rows, key width], keeps them in each request's ring, and pools, rotates, quantizes and stores
/// those a request's rows complete. One launch over `requests`.
pub fn update_pooled_keys(name: &str, raw_keys: Tensor, requests: RowCountSource, index: &PooledKeyIndex) {
    let info = dsl::tensor_info(raw_keys);
    let description = UpdatePooledKeys {
        config: DsaPooledIndexCacheUpdateKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            next_n: index.verify_rows,
            pool_size: index.tokens_per_pool,
            tail_ring: index.tail_ring,
            index_dim: info.last_fixed_dimension().clone(),
            block_size: index.page_tokens / index.tokens_per_pool,
            input_dtype: info.dtype,
            cache_dtype: KEY_DTYPE,
        },
        requests,
    };
    dsl::record_op(name, Box::new(description), vec![raw_keys], vec![], vec![]);
}

#[derive(Clone, Debug)]
struct UpdatePooledKeys {
    config: DsaPooledIndexCacheUpdateKernelConfig,
    requests: RowCountSource,
}

impl SingleKernelOp for UpdatePooledKeys {
    type Spec = DsaPooledIndexCacheUpdateSpec;

    fn config(&self) -> &DsaPooledIndexCacheUpdateKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DsaPooledIndexCacheUpdateKernelInput {
        DsaPooledIndexCacheUpdateKernelInput { num_requests: batch.resolve_row_count(self.requests) }
    }
}

/// A prefill's keys: pools, rotates, quantizes and stores the normalized keys [rows, key width] of every pool the chunks complete.
pub fn write_pooled_keys(name: &str, keys: Tensor, index: &PooledKeyIndex) {
    let info = dsl::tensor_info(keys);
    let description = WritePooledKeys {
        config: DsaPooledIndexCacheWriteKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            pool_size: index.tokens_per_pool,
            index_dim: info.last_fixed_dimension().clone(),
            block_size: index.page_tokens / index.tokens_per_pool,
            input_dtype: info.dtype,
            cache_dtype: KEY_DTYPE,
        },
    };
    dsl::record_op(name, Box::new(description), vec![keys], vec![], vec![]);
}

#[derive(Clone, Debug)]
struct WritePooledKeys {
    config: DsaPooledIndexCacheWriteKernelConfig,
}

impl SingleKernelOp for WritePooledKeys {
    type Spec = DsaPooledIndexCacheWriteSpec;

    fn config(&self) -> &DsaPooledIndexCacheWriteKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DsaPooledIndexCacheWriteKernelInput {
        let pool = self.config.pool_size;
        DsaPooledIndexCacheWriteKernelInput { num_pools: batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| (prefix + append) / pool - prefix / pool).sum() }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        self.input(batch).num_pools > 0
    }
}

// ───────────────────────── Scoring ─────────────────────────

fn check_query(name: &str, query: Tensor, head_weights: Tensor, index: &PooledKeyIndex) {
    assert_eq!(query.last_dim().get(), index.heads.get() * index.head_dim.get(), "{name}: the query must be heads·head_dim wide");
    assert_eq!(head_weights.last_dim().get(), index.heads.get(), "{name}: one weight per head");
}

/// Scores the keys each decode request held before this step, in one launch of [`PooledKeyIndex::verify_rows`] rows per request.
pub fn pooled_key_logits_verify(name: &str, query: Tensor, head_weights: Tensor, index: &PooledKeyIndex) -> Tensor {
    check_query(name, query, head_weights, index);
    let description = VerifyLogits {
        config: DsaPooledLogitsDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            next_n: index.verify_rows,
            num_heads: index.heads.clone(),
            head_dim: index.head_dim.clone(),
            pool_size: index.tokens_per_pool,
            dtype: query.dtype(),
        },
    };
    dsl::record_op(name, Box::new(description), vec![query, head_weights], vec![index.logits_output(name, query)], vec![])[0]
}

#[derive(Clone, Debug)]
struct VerifyLogits {
    config: DsaPooledLogitsDecodeKernelConfig,
}

impl SingleKernelOp for VerifyLogits {
    type Spec = DsaPooledLogitsDecodeSpec;

    fn config(&self) -> &DsaPooledLogitsDecodeKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DsaPooledLogitsDecodeRequests {
        DsaPooledLogitsDecodeRequests { prefix_lens: batch.decode_requests.iter().map(|request| request.kv_len.saturating_sub(self.config.next_n)).collect() }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        !batch.decode_requests.is_empty()
    }
}

/// Scores the keys each prefill row may select, all the chunks' rows together; the price includes the launches the rows are cut into.
///
/// The kernel was measured on one request's chunk. Chunks of several are priced as the one chunk that scores as many keys. The launch also
/// fills the columns between a short row's own keys and the longest request's, which this leaves out.
pub fn pooled_key_logits_prefill(name: &str, query: Tensor, head_weights: Tensor, index: &PooledKeyIndex) -> Tensor {
    check_query(name, query, head_weights, index);
    let description = PrefillLogits {
        config: DsaPooledLogitsPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: index.heads.clone(),
            head_dim: index.head_dim.clone(),
            pool_size: index.tokens_per_pool,
            dtype: query.dtype(),
        },
    };
    dsl::record_op(name, Box::new(description), vec![query, head_weights], vec![index.logits_output(name, query)], vec![])[0]
}

#[derive(Clone, Debug)]
struct PrefillLogits {
    config: DsaPooledLogitsPrefillKernelConfig,
}

impl SingleKernelOp for PrefillLogits {
    type Spec = DsaPooledLogitsPrefillSpec;

    fn config(&self) -> &DsaPooledLogitsPrefillKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DsaPooledLogitsPrefillKernelInput {
        let mut chunk = equivalent_chunk(&batch.prefill_chunk_pairs);
        // Fewer rows may not move it to the other kernel.
        if batch.prefill_token_count() >= SHARED_KEY_TILES_MIN_ROWS {
            chunk.num_queries = chunk.num_queries.max(SHARED_KEY_TILES_MIN_ROWS);
        }
        chunk
    }
    fn work_input(&self, batch: &IterationBatch) -> Option<DsaPooledLogitsPrefillKernelInput> {
        Some(equivalent_chunk(&batch.prefill_chunk_pairs))
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        !batch.prefill_chunk_pairs.is_empty()
    }
}

/// The one chunk that scores as many keys as all `chunks`: with their rows if they have a prefix on average, else with fewer rows and none.
fn equivalent_chunk(chunks: &[(u32, u32)]) -> DsaPooledLogitsPrefillKernelInput {
    let rows: u64 = chunks.iter().map(|&(_, append)| u64::from(append)).sum();
    // A row at position p has p tokens before it, so a chunk has append·(2·prefix + append) / 2 in all.
    let twice_read: u64 = chunks.iter().map(|&(prefix, append)| u64::from(append) * (2 * u64::from(prefix) + u64::from(append))).sum();
    match twice_read.checked_sub(rows * rows) {
        Some(before) => DsaPooledLogitsPrefillKernelInput { num_queries: rows as u32, prefix_len: (before / (2 * rows).max(1)) as u32 },
        None => DsaPooledLogitsPrefillKernelInput { num_queries: twice_read.isqrt() as u32, prefix_len: 0 },
    }
}

// ───────────────────────── Selecting ─────────────────────────

/// Selects the best pools of each decode row, each within its own context.
pub fn pooled_key_topk_verify(name: &str, logits: Tensor, index: &PooledKeyIndex) -> Tensor {
    let max_pools = Dim::param("max_pools", index.max_pools());
    let description = VerifyTopk {
        config: DsaPersistentTopkDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            next_n: index.verify_rows,
            max_model_len: max_pools.clone(),
            top_k: index.selected_pools,
            logits_row_stride: max_pools,
            logits_dtype: logits.dtype(),
            index_dtype: INDEX_DTYPE.into(),
            context_mode: "uniform_random".into(),
        },
        tokens_per_pool: index.tokens_per_pool,
    };
    dsl::record_op(name, Box::new(description), vec![logits], vec![index.selection_output(name, logits)], vec![])[0]
}

#[derive(Clone, Debug)]
struct VerifyTopk {
    config: DsaPersistentTopkDecodeKernelConfig,
    tokens_per_pool: u32,
}

impl SingleKernelOp for VerifyTopk {
    type Spec = DsaPersistentTopkDecodeSpec;

    fn config(&self) -> &DsaPersistentTopkDecodeKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DsaPersistentTopkDecodeRequests {
        DsaPersistentTopkDecodeRequests { context_lens: batch.decode_requests.iter().map(|request| request.kv_len / self.tokens_per_pool).collect() }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        !batch.decode_requests.is_empty()
    }
}

/// Selects the best pools of each prefill row over scores as wide as the longest context, slice by slice. No launch while a row takes every
/// pool.
pub fn pooled_key_topk_prefill(name: &str, logits: Tensor, index: &PooledKeyIndex) -> Tensor {
    let description = PrefillTopk {
        config: LogitsTopkByWidthKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), top_k: index.selected_pools, dtype: logits.dtype() },
        index: index.clone(),
    };
    dsl::record_op(name, Box::new(description), vec![logits], vec![index.selection_output(name, logits)], vec![])[0]
}

struct PrefillTopk {
    config: LogitsTopkByWidthKernelConfig,
    index: PooledKeyIndex,
}

impl OpDescription for PrefillTopk {
    fn fold_key(&self) -> String {
        format!("logits_topk_by_width one_launch_per_slice {:?} {:?}", self.config, self.index)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<LogitsTopkByWidthSpec>(call_name, config.compute_dtype())?;
        Ok(Box::new(BuiltPrefillTopk { kernel: LogitsTopkByWidthKernel::build(name.clone(), config, bridge)?, name, index: self.index.clone() }))
    }
}

struct BuiltPrefillTopk {
    name: String,
    kernel: LogitsTopkByWidthKernel,
    index: PooledKeyIndex,
}

impl BuiltOp for BuiltPrefillTopk {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let metrics = if active { sum_launches(&self.kernel, self.index.prefill_selections(batch)) } else { LeafMetrics::ZERO };
        evaluator.push(metrics, || {
            let first = self.index.prefill_selections(batch).into_iter().next();
            first.unwrap_or(LogitsTopkByWidthKernelInput { num_rows: 0, num_columns: self.index.prefill_width(batch) }).into()
        });
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        !self.index.prefill_selections(batch).is_empty()
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<OpLaunches> {
        Some(OpLaunches::of(self.index.prefill_selections(batch)))
    }
}

/// The rows an expansion covers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolRows {
    /// The decode requests, [`PooledKeyIndex::verify_rows`] rows each; priced at the longest context.
    Verify,
    /// The prefill chunks; priced at the mean of the rows' contexts.
    Prefill,
}

/// Turns each row's selected pools, and the tokens of its own pool up to itself, into cache slots packed at the front of the row:
/// [rows, expanded_tokens] (int32, held as fp32).
pub fn expand_selected_pools(name: &str, selected: Tensor, rows: PoolRows, index: &PooledKeyIndex) -> Tensor {
    let description = ExpandSelectedPools {
        config: DsaPooledTopkPageTableKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            next_n: if rows == PoolRows::Verify { index.verify_rows } else { 1 },
            max_model_len: Dim::param("max_model_len", index.max_model_len),
            top_k: index.selected_pools,
            kpool: index.tokens_per_pool,
            page_table_width: index.expanded_tokens,
            block_size: index.page_tokens,
            index_dtype: INDEX_DTYPE.into(),
        },
        rows,
        row_count_source: dsl::tensor_info(selected).row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![selected.shape()[0].clone(), Extent::Fixed(Dim::param("expanded_tokens", index.expanded_tokens))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(description), vec![selected], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct ExpandSelectedPools {
    config: DsaPooledTopkPageTableKernelConfig,
    rows: PoolRows,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for ExpandSelectedPools {
    type Spec = DsaPooledTopkPageTableSpec;

    fn config(&self) -> &DsaPooledTopkPageTableKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> DsaPooledTopkPageTableKernelInput {
        let rows = batch.resolve_row_count(self.row_count_source);
        let context = match self.rows {
            PoolRows::Verify => batch.longest_decode_context().unwrap_or(0),
            PoolRows::Prefill => {
                let tokens: u64 = batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| u64::from(append) * u64::from(prefix + append / 2)).sum();
                (tokens / u64::from(rows.max(1))) as u32
            }
        };
        DsaPooledTopkPageTableKernelInput { batch_size: rows / self.config.next_n, context_len: context / self.config.kpool }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        self.input(batch).batch_size > 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use language::batch::DecodeRequest;

    fn index() -> PooledKeyIndex {
        PooledKeyIndex {
            heads: 16.into(),
            head_dim: 128.into(),
            tokens_per_pool: 4,
            selected_pools: 511,
            expanded_tokens: 2048,
            page_tokens: 64,
            tail_ring: 32,
            verify_rows: 8,
            max_model_len: 1 << 20,
            max_logits_bytes: 512 << 20,
            logits_width_step: 128,
        }
    }

    fn prefill(chunks: &[(u32, u32)]) -> IterationBatch {
        let tokens = chunks.iter().map(|&(_, append)| append).sum();
        IterationBatch { token_count: tokens, padded_token_count: tokens, request_count: chunks.len() as u32, prefill_chunk_pairs: chunks.to_vec(), ..Default::default() }
    }

    fn slices(chunks: &[(u32, u32)]) -> Vec<(u32, u32)> {
        index().prefill_selections(&prefill(chunks)).iter().map(|launch| (launch.num_rows, launch.num_columns)).collect()
    }

    #[test]
    fn a_prefill_selects_over_the_longest_context_in_slices_of_the_byte_budget() {
        // 40,959 tokens before the last row: 10,239 pools, 10,240 columns, 13,107 rows in 512 MiB.
        assert_eq!(slices(&[(32_768, 8192)]), [(8192, 10_240)]);
        assert_eq!(slices(&[(32_768, 8000), (0, 192)]), [(8192, 10_240)]);
        assert_eq!(slices(&[(98_304, 8192)]), [(5041, 26_624), (3151, 26_624)]);
        // Up to 384 columns a row takes every pool, so nothing is selected.
        assert_eq!(slices(&[(0, 1540)]), []);
        assert_eq!(slices(&[(0, 1541)]), [(1541, 512)]);
    }

    #[test]
    fn packed_chunks_score_as_one_chunk_with_as_many_keys() {
        let equivalent = |chunks: &[(u32, u32)]| { let input = equivalent_chunk(chunks); (input.num_queries, input.prefix_len) };
        for (prefix, append) in [(0, 1), (0, 8_192), (64, 300), (122_880, 8_192)] {
            assert_eq!(equivalent(&[(prefix, append)]), (append, prefix));
        }
        // 100 rows after 1,000 tokens and 100 after none read 110,000 tokens: 200 rows after 450.
        assert_eq!(equivalent(&[(1_000, 100), (0, 100)]), (200, 450));
        // 32 chunks of 256 rows read as much as the first 1,448 rows of a prompt, not as 32 launches.
        assert_eq!(equivalent(&[(0, 256); 32]), (1_448, 0));
    }

    #[test]
    fn a_chunk_writes_the_pools_it_completes() {
        let write = WritePooledKeys {
            config: DsaPooledIndexCacheWriteKernelConfig { backends: Vec::new(), gpu_name: String::new(), pool_size: 4, index_dim: 128.into(), block_size: 16, input_dtype: DType::Bf16, cache_dtype: KEY_DTYPE },
        };
        assert_eq!(write.input(&prefill(&[(3, 1), (0, 9), (8, 2)])).num_pools, 3);
        assert!(!write.launches(&prefill(&[(8, 2)])));
    }

    #[test]
    fn a_verify_row_scores_what_was_cached_before_its_step() {
        let batch = IterationBatch { decode_requests: vec![DecodeRequest { kv_len: 1008, query_len: 8, committed_rows: 0 }], ..Default::default() };
        let logits = VerifyLogits {
            config: DsaPooledLogitsDecodeKernelConfig { backends: Vec::new(), gpu_name: String::new(), next_n: 8, num_heads: 16.into(), head_dim: 128.into(), pool_size: 4, dtype: KEY_DTYPE },
        };
        assert_eq!(logits.input(&batch).prefix_lens, [1000]);
    }

    #[test]
    fn short_chunks_are_scored_by_the_kernel_of_all_their_rows() {
        let op = PrefillLogits {
            config: DsaPooledLogitsPrefillKernelConfig { backends: Vec::new(), gpu_name: String::new(), num_heads: 16.into(), head_dim: 128.into(), pool_size: 4, dtype: KEY_DTYPE },
        };
        let rows = |chunks: &[(u32, u32)]| {
            let batch = IterationBatch { prefill_chunk_pairs: chunks.to_vec(), ..Default::default() };
            (op.input(&batch).num_queries, op.work_input(&batch).unwrap().num_queries)
        };
        // 2 x 32 rows score as many keys as 45 rows do, and run on the kernel that starts at 64.
        assert_eq!(rows(&[(0, 32), (0, 32)]), (64, 45));
        assert_eq!(rows(&[(0, 31), (0, 32)]), (44, 44));
        assert_eq!(rows(&[(0, 63)]), (63, 63));
        assert_eq!(rows(&[(0, 64)]), (64, 64));
        assert_eq!(rows(&[(0, 300), (0, 400)]), (500, 500));
    }
}
