//! vLLM 的变长分页 attention：一次发射处理这一迭代的全部请求（prefill chunk 和 decode 一起）→ L1 `fa4_varlen_attention`、
//! `rel_bias_attention`（带相对位置偏置）；以及单独发射的 KV 写入 → L1 `kv_cache_append`。

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    Fa4VarlenAttentionKernel, Fa4VarlenAttentionKernelConfig, Fa4VarlenAttentionKernelInput, Fa4VarlenAttentionSpec, KvCacheAppendKernel, KvCacheAppendKernelConfig, KvCacheAppendKernelInput, KvCacheAppendSpec, RelBiasAttentionKernel, RelBiasAttentionKernelConfig, RelBiasAttentionKernelInput, RelBiasAttentionSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, PagedKvCache};

/// query/key 和 value 的头宽可以不同的 attention 的一个 rank 上的头。
#[derive(Clone, Debug)]
pub struct VarlenAttentionHeads {
    pub query_heads: Dim,
    pub kv_heads: Dim,
    pub head_dim: Dim,
    pub value_head_dim: Dim,
}

/// 把这一迭代新 token 的 key、value 写进分页 KV cache → L1 `kv_cache_append`。value 的头宽和 key 相同时 config 里不单列。
pub fn kv_cache_append(name: &str, key: Tensor, value: Tensor, heads: &VarlenAttentionHeads, cache: &PagedKvCache) {
    let key_info = dsl::tensor_info(key);
    let value_info = dsl::tensor_info(value);
    assert_eq!(key_info.last_fixed_dimension().get(), heads.kv_heads.get() * heads.head_dim.get(), "{name}: key 的宽度应为 kv_heads·head_dim");
    assert_eq!(value_info.last_fixed_dimension().get(), heads.kv_heads.get() * heads.value_head_dim.get(), "{name}: value 的宽度应为 kv_heads·value_head_dim");
    assert_eq!(key_info.shape[0], value_info.shape[0], "{name}: key 和 value 的行数应相同");
    let op_description = KvCacheAppendOpDescription {
        config: KvCacheAppendKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            head_dim_v: (heads.value_head_dim.get() != heads.head_dim.get()).then(|| heads.value_head_dim.clone()),
            block_size: cache.block_size,
            input_dtype: key_info.dtype,
            kv_dtype: cache.dtype,
            cache_layout: cache.layout.clone(),
            scale_granularity: cache.scale_granularity.clone(),
        },
        row_count_source: key_info.row_count_source(),
    };
    dsl::record_op(name, Box::new(op_description), vec![key, value], vec![], vec![]);
}

/// 分页 KV cache 的物理约定（读的一侧）。
#[derive(Clone, Debug)]
pub struct VarlenKvCache {
    pub dtype: DType,
    pub page_size: u32,
    pub layout: String,
    pub max_model_len: u32,
}

/// FA4 的变长 attention。window 为 0 是全局 attention；sinks 是滑窗带 attention sink；cuda_graph 是部署是否捕获 CUDA graph。
/// uniform_decode_rows：每个请求都只有一个 query token 时，发射补齐到的请求数；否则这个行数是 0。
pub fn varlen_attention(name: &str, query: Tensor, heads: &VarlenAttentionHeads, cache: &VarlenKvCache, window: u32, sinks: bool, cuda_graph: bool,
    uniform_decode_rows: RowCountSource) -> Tensor {
    let query_info = dsl::tensor_info(query);
    assert_eq!(query_info.last_fixed_dimension().get(), heads.query_heads.get() * heads.head_dim.get(), "{name}: query 的宽度应为 query_heads·head_dim");
    let op_description = Fa4VarlenAttentionOpDescription {
        config: Fa4VarlenAttentionKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim_qk: heads.head_dim.clone(),
            head_dim_v: heads.value_head_dim.clone(),
            window,
            sinks,
            page_size: cache.page_size,
            kv_layout: cache.layout.clone(),
            q_dtype: query_info.dtype,
            kv_dtype: cache.dtype,
            max_model_len: cache.max_model_len,
            cuda_graph,
        },
        row_count_source: uniform_decode_rows,
    };
    let output_width = heads.query_heads.clone() * heads.value_head_dim.clone();
    let output = NewOutput { name: format!("{name}.output"), shape: vec![query_info.shape[0].clone(), Extent::Fixed(output_width)], dtype: query_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![query], vec![output], vec![])[0]
}

/// attention logits 上加相对位置偏置的变长 attention。relative 是每个 query 头的位置特征 [rows, query_heads·d_rel]，
/// relative_extent 是偏置覆盖的距离；is_local 是滑窗层。uniform_decode_rows 同 [`varlen_attention`]。
pub fn rel_bias_attention(name: &str, query: Tensor, relative: Tensor, heads: &VarlenAttentionHeads, cache: &VarlenKvCache, is_local: bool, relative_extent: u32,
    uniform_decode_rows: RowCountSource) -> Tensor {
    let query_info = dsl::tensor_info(query);
    assert_eq!(query_info.last_fixed_dimension().get(), heads.query_heads.get() * heads.head_dim.get(), "{name}: query 的宽度应为 query_heads·head_dim");
    assert_eq!(heads.value_head_dim.get(), heads.head_dim.get(), "{name}: 这个 kernel 的 value 头宽和 key 相同");
    let op_description = RelBiasAttentionOpDescription {
        config: RelBiasAttentionKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            is_local,
            rel_extent: relative_extent,
            page_size: cache.page_size,
            kv_layout: cache.layout.clone(),
            q_dtype: query_info.dtype,
            kv_dtype: cache.dtype,
            max_model_len: cache.max_model_len,
        },
        row_count_source: uniform_decode_rows,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: query_info.shape.clone(), dtype: query_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![query, relative], vec![output], vec![])[0]
}

/// 每个请求的 (query 行数, 上下文长度)：先 prefill chunk，再 decode。
fn query_context_pairs(batch: &IterationBatch) -> Vec<(u32, u32)> {
    let prefills = batch.prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| (appended_tokens, prefix_tokens + appended_tokens));
    prefills.chain(batch.decode_requests.iter().map(|request| (request.query_len, request.kv_len))).collect()
}

struct KvCacheAppendOpDescription {
    config: KvCacheAppendKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for KvCacheAppendOpDescription {
    fn fold_key(&self) -> String {
        format!("kv_cache_append {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<KvCacheAppendSpec>(call_name, config.compute_dtype())?;
        let kernel = KvCacheAppendKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltKvCacheAppendOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltKvCacheAppendOp {
    name: String,
    kernel: KvCacheAppendKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltKvCacheAppendOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, KvCacheAppendKernelInput { num_tokens: rows }, active, evaluator);
    }
}

struct Fa4VarlenAttentionOpDescription {
    config: Fa4VarlenAttentionKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for Fa4VarlenAttentionOpDescription {
    fn fold_key(&self) -> String {
        format!("fa4_varlen_attention {:?} padded_requests={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<Fa4VarlenAttentionSpec>(call_name, config.compute_dtype())?;
        let kernel = Fa4VarlenAttentionKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFa4VarlenAttentionOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltFa4VarlenAttentionOp {
    name: String,
    kernel: Fa4VarlenAttentionKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltFa4VarlenAttentionOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, Fa4VarlenAttentionKernelInput { query_context_pairs: query_context_pairs(batch), padded_requests: rows }, active, evaluator);
    }
}

struct RelBiasAttentionOpDescription {
    config: RelBiasAttentionKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for RelBiasAttentionOpDescription {
    fn fold_key(&self) -> String {
        format!("rel_bias_attention {:?} padded_requests={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<RelBiasAttentionSpec>(call_name, config.compute_dtype())?;
        let kernel = RelBiasAttentionKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltRelBiasAttentionOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltRelBiasAttentionOp {
    name: String,
    kernel: RelBiasAttentionKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltRelBiasAttentionOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, RelBiasAttentionKernelInput { query_context_pairs: query_context_pairs(batch), padded_requests: rows }, active, evaluator);
    }
}
