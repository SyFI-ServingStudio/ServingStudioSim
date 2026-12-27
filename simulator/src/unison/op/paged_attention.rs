//! 整批一次发射、从分页 KV cache 直接读的 attention → L1 `paged_attn_batch_decode`、`paged_attn_batch_prefill`。
//! 请求取自当前批次的 `decode_requests` / `prefill_chunk_pairs`；
//! 同一迭代分几次发射时，部署把请求分到几份命名批次，各写一个 `dsl::on_batch`。
//! 以及 attention 前把 QK norm、rope、输出门融在一起的 kernel → L1 `qk_rms_norm_rope_gate`。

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

/// 当前批次的 decode 请求一次发射，每个请求 rows_per_request 行 query。sliding_window 含 query 自己那一行，所以一个请求最多读
/// `sliding_window + rows_per_request − 1` 个 key。output 是全部行的 attention 输出（和 query 同 shape），这次发射写其中
/// 这些请求的行。没有 decode 请求时写零。launched_requests 是发射的请求数：部署补齐到捕获尺寸时大于真实请求数，不补齐时给 None。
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
    assert_eq!(query_info.last_fixed_dimension().get(), heads.query_heads.get() * heads.head_dim.get(), "{name}: {} 的宽度应为 query_heads·head_dim", query_info.name);
    dsl::expect_shape(name, output, &query_info.shape);
    (query_info.dtype, output.dtype())
}

struct PagedBatchDecodeOpDescription {
    config: PagedAttnBatchDecodeKernelConfig,
    /// 一个请求最多读多少个 key。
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

/// 当前批次的 prefill chunk 一次发射，因果 attention。sliding_window 含 query 自己那一行，所以前缀最多读 `sliding_window − 1` 个 key。
/// output 同 [`paged_batch_decode`]。没有 prefill 请求时写零。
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
    /// 一个请求最多读多少个已缓存的 key。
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

/// 打包的投影输出 [rows, (query 门 + query + key + value)] 一次过 QK 的 RMSNorm、rope，并切出输出门。rotary_dim 是每个头里旋转的维数，
/// mrope 是多段位置。返回同宽的 [rows, 2·query + 2·kv]，各段由调用方用 `dsl::define_parts` 标。
pub fn qk_rms_norm_rope_gate(name: &str, packed: Tensor, heads: &AttentionHeads, rotary_dim: Dim, mrope: bool) -> Tensor {
    let info = dsl::tensor_info(packed);
    let width = 2 * (heads.query_heads.get() + heads.kv_heads.get()) * heads.head_dim.get();
    assert_eq!(info.last_fixed_dimension().get(), width, "{name}: 输入宽度应为 2·query + 2·kv");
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
