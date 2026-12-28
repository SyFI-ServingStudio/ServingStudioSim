//! Attention that reads the paged KV cache directly, one launch per batch → L1 `paged_attn_batch_decode`,
//! `paged_attn_batch_prefill`. The requests are the current batch's `decode_requests` / `prefill_chunk_pairs`. When an iteration
//! needs several launches, the deployment splits the requests into named batches, with one `dsl::on_batch` each. Also the kernel
//! before attention that fuses QK norm, rope and the output gate → L1 `qk_rms_norm_rope_gate`.

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    PagedAttnBatchDecodeKernel, PagedAttnBatchDecodeKernelConfig,
    PagedAttnBatchDecodeKernelInput, PagedAttnBatchDecodeSpec, PagedAttnBatchPrefillKernel, PagedAttnBatchPrefillKernelConfig,
    PagedAttnBatchPrefillKernelInput, PagedAttnBatchPrefillSpec, QkRmsNormRopeGateKernel, QkRmsNormRopeGateKernelConfig,
    QkRmsNormRopeGateKernelInput, QkRmsNormRopeGateSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, AttentionHeads, BuiltOp, OpDescription};

/// One launch for the current batch's decode requests, rows_per_request query rows each. sliding_window includes the query's own
/// row, so a request reads at most `sliding_window + rows_per_request − 1` keys. output is the attention output of all rows
/// (query's shape), of which this launch writes these requests' rows. Writes zero without decode requests. launched_requests is
/// the launched request count: above the real count when the deployment pads to a capture size, None without padding.
pub fn paged_batch_decode(name: &str, query: Tensor, kv_dtype: DType, output: Tensor, rows_per_request: u32, sliding_window: Option<u32>, launched_requests: Option<RowCountSource>, heads: &AttentionHeads) {
    let (query_dtype, output_dtype) = check_query(name, query, output, heads);
    let description = PagedBatchDecodeOpDescription {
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
        longest_read: sliding_window.map_or(u32::MAX, |window| window.saturating_add(rows_per_request - 1)),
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

struct PagedBatchDecodeOpDescription {
    config: PagedAttnBatchDecodeKernelConfig,
    /// The most keys one request reads.
    longest_read: u32,
    launched_requests: Option<RowCountSource>,
}

impl OpDescription for PagedBatchDecodeOpDescription {
    fn fold_key(&self) -> String {
        format!("paged_attn_batch_decode {:?} longest_read={} launched={:?}", self.config, self.longest_read, self.launched_requests)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<PagedAttnBatchDecodeSpec>(call_name, config.compute_dtype())?;
        let kernel = PagedAttnBatchDecodeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPagedBatchDecodeOp { name, kernel, longest_read: self.longest_read, launched_requests: self.launched_requests }))
    }
}

struct BuiltPagedBatchDecodeOp {
    name: String,
    kernel: PagedAttnBatchDecodeKernel,
    longest_read: u32,
    launched_requests: Option<RowCountSource>,
}

impl BuiltOp for BuiltPagedBatchDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let reads = || batch.decode_requests.iter().map(|request| request.kv_len.min(self.longest_read));
        let input = PagedAttnBatchDecodeKernelInput {
            batch_size: self.launched_requests.map_or_else(|| batch.decode_request_count(), |rows| batch.resolve_row_count(rows)),
            max_kv_len: reads().max().unwrap_or(0),
            total_kv_len: reads().map(|read| u64::from(read.max(1))).sum(),
        };
        eval_atomic_op(&self.kernel, input, active && !batch.decode_requests.is_empty(), evaluator);
    }
}

/// One launch for the current batch's prefill chunks, causal attention. sliding_window includes the query's own row, so at most
/// `sliding_window − 1` prefix keys are read. output is as in [`paged_batch_decode`]. Writes zero without prefill requests.
pub fn paged_batch_prefill(name: &str, query: Tensor, kv_dtype: DType, output: Tensor, sliding_window: Option<u32>, heads: &AttentionHeads) {
    let (query_dtype, output_dtype) = check_query(name, query, output, heads);
    let description = PagedBatchPrefillOpDescription {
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

struct PagedBatchPrefillOpDescription {
    config: PagedAttnBatchPrefillKernelConfig,
    /// The most cached keys one request reads.
    longest_prefix: u32,
}

impl OpDescription for PagedBatchPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("paged_attn_batch_prefill {:?} longest_prefix={}", self.config, self.longest_prefix)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<PagedAttnBatchPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = PagedAttnBatchPrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPagedBatchPrefillOp { name, kernel, longest_prefix: self.longest_prefix }))
    }
}

struct BuiltPagedBatchPrefillOp {
    name: String,
    kernel: PagedAttnBatchPrefillKernel,
    longest_prefix: u32,
}

impl BuiltOp for BuiltPagedBatchPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let requests = batch.prefill_chunk_pairs.iter().map(|&(prefix, append)| (prefix.min(self.longest_prefix), append)).collect();
        eval_atomic_op(&self.kernel, PagedAttnBatchPrefillKernelInput { requests }, active && !batch.prefill_chunk_pairs.is_empty(), evaluator);
    }
}

/// Applies the QK RMSNorm and rope to the packed projection output [rows, (query gate + query + key + value)] in one launch and
/// splits off the output gate. rotary_dim is the rotated dimensions per head; mrope means multi-section positions. Returns [rows,
/// 2·query + 2·kv], equally wide; the caller names the parts with `dsl::define_parts`.
pub fn qk_rms_norm_rope_gate(name: &str, packed: Tensor, heads: &AttentionHeads, rotary_dim: Dim, mrope: bool) -> Tensor {
    let info = dsl::tensor_info(packed);
    let width = 2 * (heads.query_heads.get() + heads.kv_heads.get()) * heads.head_dim.get();
    assert_eq!(info.last_fixed_dimension().get(), width, "{name}: the input must be 2·query + 2·kv wide");
    let op_description = QkRmsNormRopeGateOpDescription {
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

struct QkRmsNormRopeGateOpDescription {
    config: QkRmsNormRopeGateKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for QkRmsNormRopeGateOpDescription {
    fn fold_key(&self) -> String {
        format!("qk_rms_norm_rope_gate {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<QkRmsNormRopeGateSpec>(call_name, config.compute_dtype())?;
        let kernel = QkRmsNormRopeGateKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltQkRmsNormRopeGateOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltQkRmsNormRopeGateOp {
    name: String,
    kernel: QkRmsNormRopeGateKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltQkRmsNormRopeGateOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, QkRmsNormRopeGateKernelInput { num_tokens: rows }, active, evaluator);
    }
}
