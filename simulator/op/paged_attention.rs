//! Attention that reads the paged KV cache directly, one launch per batch → L1 `paged_attn_batch_decode`,
//! `paged_attn_batch_prefill`. The requests are the current batch's `decode_requests` / `prefill_chunk_pairs`. When an iteration
//! needs several launches, the deployment splits the requests into named batches, with one `dsl::on_batch` each. Also the kernel
//! before attention that fuses QK norm, rope and the output gate → L1 `qk_rms_norm_rope_gate`.

use kernel::bridge::DType;
use kernel::kernels::{
    FusedFp8QkvKvCacheKernelConfig, FusedFp8QkvKvCacheKernelInput, FusedFp8QkvKvCacheSpec,
    PagedAttnBatchDecodeKernelConfig,
    PagedAttnBatchDecodeKernelInput, PagedAttnBatchDecodeSpec, PagedAttnBatchPrefillKernelConfig,
    PagedAttnBatchPrefillKernelInput, PagedAttnBatchPrefillSpec, QkRmsNormRopeGateKernelConfig,
    QkRmsNormRopeGateKernelInput, QkRmsNormRopeGateSpec,
};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::{AttentionHeads, SingleKernelOp};

/// Quantize Q and store K and V into separate FP8 E4M3 pools in the same launch.
/// Each write uses a token slot, independent of the reader's page size.
pub fn fused_fp8_qkv_kv_cache(name: &str, query: Tensor, key: Tensor, value: Tensor, heads: &AttentionHeads) -> Tensor {
    let rows = query.shape()[0].clone();
    for (tensor, count) in [(query, &heads.query_heads), (key, &heads.kv_heads), (value, &heads.kv_heads)] {
        let info = dsl::tensor_info(tensor);
        assert_eq!(info.dtype, DType::Bf16, "{name}: {} must be BF16", info.name);
        dsl::expect_shape(name, tensor, &[rows.clone(), Extent::Fixed(count.clone() * heads.head_dim.clone())]);
    }
    let description = FusedFp8QkvKvCache {
        config: FusedFp8QkvKvCacheKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            dtype: query.dtype(),
        },
        rows: dsl::tensor_info(query).row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.query"), shape: query.shape(), dtype: DType::Fp8E4m3 };
    dsl::record_op(name, Box::new(description), vec![query, key, value], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct FusedFp8QkvKvCache {
    config: FusedFp8QkvKvCacheKernelConfig,
    rows: RowCountSource,
}

impl SingleKernelOp for FusedFp8QkvKvCache {
    type Spec = FusedFp8QkvKvCacheSpec;

    fn config(&self) -> &FusedFp8QkvKvCacheKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> FusedFp8QkvKvCacheKernelInput {
        FusedFp8QkvKvCacheKernelInput { num_tokens: batch.resolve_row_count(self.rows) }
    }
}

/// A window can shorten the lengths passed to the kernel or mask keys inside it.
/// Both methods limit reads, but the launch geometry can depend on the full lengths.
#[derive(Clone, Copy, Debug)]
pub enum DecodeWindow {
    Global,
    Cropped(u32),
    Masked(u32),
}

impl From<Option<u32>> for DecodeWindow {
    fn from(window: Option<u32>) -> Self {
        window.map_or(Self::Global, Self::Cropped)
    }
}

/// One launch for the current batch's decode requests, rows_per_request query rows each. The window includes the query's own
/// row, so a request reads at most `sliding_window + rows_per_request − 1` keys. output is the attention output of all rows
/// (query's shape), of which this launch writes these requests' rows. Writes zero without decode requests. launched_requests is
/// the launched request count: above the real count when the deployment pads to a capture size, None without padding.
pub fn paged_batch_decode(name: &str, query: Tensor, kv_dtype: DType, output: Tensor, rows_per_request: u32, window: impl Into<DecodeWindow>, launched_requests: Option<RowCountSource>, heads: &AttentionHeads) {
    let (query_dtype, output_dtype) = check_query(name, query, output, heads);
    let (sliding_window, length_cap) = match window.into() {
        DecodeWindow::Global => (None, u32::MAX),
        DecodeWindow::Cropped(size) => (Some(size), size.saturating_add(rows_per_request - 1)),
        DecodeWindow::Masked(size) => (Some(size), u32::MAX),
    };
    let description = PagedBatchDecode {
        config: PagedAttnBatchDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            q_dtype: query_dtype,
            kv_dtype,
            o_dtype: output_dtype,
            sliding_window,
            q_len: (rows_per_request > 1).then_some(rows_per_request),
        },
        length_cap,
        launched_requests,
    };
    dsl::record_op(name, Box::new(description), vec![query], vec![], vec![output]);
}

fn check_query(name: &str, query: Tensor, output: Tensor, heads: &AttentionHeads) -> (DType, DType) {
    let query_info = dsl::tensor_info(query);
    assert_eq!(query_info.last_fixed_dimension().get(), heads.query_heads.get() * heads.head_dim.get(), "{name}: {} must be query_heads·head_dim wide", query_info.name);
    dsl::expect_shape(name, output, &query_info.shape);
    (query_info.dtype, output.dtype())
}

#[derive(Clone, Debug)]
struct PagedBatchDecode {
    config: PagedAttnBatchDecodeKernelConfig,
    /// Upper bound on the length passed to the kernel for each request.
    length_cap: u32,
    launched_requests: Option<RowCountSource>,
}

impl SingleKernelOp for PagedBatchDecode {
    type Spec = PagedAttnBatchDecodeSpec;

    fn config(&self) -> &PagedAttnBatchDecodeKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> PagedAttnBatchDecodeKernelInput {
        let lengths = || batch.decode_requests.iter().map(|request| request.kv_len.min(self.length_cap));
        let input = PagedAttnBatchDecodeKernelInput {
            batch_size: self.launched_requests.map_or_else(|| batch.decode_request_count(), |rows| batch.resolve_row_count(rows)),
            max_kv_len: lengths().max().unwrap_or(0),
            total_kv_len: lengths().map(|len| u64::from(len.max(1))).sum(),
        };
        input
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        !batch.decode_requests.is_empty()
    }
}

/// One launch for the current batch's prefill chunks, causal attention. sliding_window includes the query's own row, so at most
/// `sliding_window − 1` prefix keys are read. output is as in [`paged_batch_decode`]. Writes zero without prefill requests.
pub fn paged_batch_prefill(name: &str, query: Tensor, kv_dtype: DType, output: Tensor, sliding_window: Option<u32>, heads: &AttentionHeads) {
    let (query_dtype, output_dtype) = check_query(name, query, output, heads);
    let description = PagedBatchPrefill {
        config: PagedAttnBatchPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            q_dtype: query_dtype,
            kv_dtype,
            o_dtype: output_dtype,
            sliding_window,
        },
        longest_prefix: sliding_window.map_or(u32::MAX, |window| window.saturating_sub(1)),
    };
    dsl::record_op(name, Box::new(description), vec![query], vec![], vec![output]);
}

#[derive(Clone, Debug)]
struct PagedBatchPrefill {
    config: PagedAttnBatchPrefillKernelConfig,
    /// The most cached keys one request reads.
    longest_prefix: u32,
}

impl SingleKernelOp for PagedBatchPrefill {
    type Spec = PagedAttnBatchPrefillSpec;

    fn config(&self) -> &PagedAttnBatchPrefillKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> PagedAttnBatchPrefillKernelInput {
        let requests = batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| (prefix.min(self.longest_prefix), append)).collect();
        PagedAttnBatchPrefillKernelInput { requests }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        !batch.prefill_chunk_pairs.is_empty()
    }
}

/// Applies the QK RMSNorm and rope to the packed projection output [rows, (query gate + query + key + value)] in one launch and
/// splits off the output gate. rotary_dim is the rotated dimensions per head; mrope means multi-section positions. Returns [rows,
/// 2·query + 2·kv], equally wide; the caller names the parts with `dsl::define_parts`.
pub fn qk_rms_norm_rope_gate(name: &str, packed: Tensor, heads: &AttentionHeads, rotary_dim: Dim, mrope: bool) -> Tensor {
    let info = dsl::tensor_info(packed);
    let width = 2 * (heads.query_heads.get() + heads.kv_heads.get()) * heads.head_dim.get();
    assert_eq!(info.last_fixed_dimension().get(), width, "{name}: the input must be 2·query + 2·kv wide");
    let op_description = QkRmsNormRopeGate {
        config: QkRmsNormRopeGateKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_q_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            rotary_dim,
            mrope,
            dtype: info.dtype,
        },
        row_count_source: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: info.shape.clone(), dtype: info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![packed], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct QkRmsNormRopeGate {
    config: QkRmsNormRopeGateKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for QkRmsNormRopeGate {
    type Spec = QkRmsNormRopeGateSpec;

    fn config(&self) -> &QkRmsNormRopeGateKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> QkRmsNormRopeGateKernelInput {
        let rows = batch.resolve_row_count(self.row_count_source);
        QkRmsNormRopeGateKernelInput { num_tokens: rows }
    }
}

