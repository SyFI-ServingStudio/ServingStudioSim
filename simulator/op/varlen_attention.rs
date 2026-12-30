//! vLLM's variable-length paged attention, one launch for all of an iteration's requests (prefill chunks and decode together) → L1
//! `fa3_varlen_attention`, `fa4_varlen_attention`, `rel_bias_attention` (with relative position bias); and the KV write as its own launch → L1 `kv_cache_append`.

use kernel::bridge::DType;
use kernel::kernels::{
    Fa3VarlenAttentionKernelConfig, Fa3VarlenAttentionKernelInput, Fa3VarlenAttentionSpec, Fa4VarlenAttentionKernelConfig, Fa4VarlenAttentionKernelInput, Fa4VarlenAttentionSpec, KvCacheAppendKernelConfig, KvCacheAppendKernelInput, KvCacheAppendSpec, RelBiasAttentionKernelConfig, RelBiasAttentionKernelInput, RelBiasAttentionSpec,
};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::{AttentionHeads, PagedKvCache, SingleKernelOp};

/// The heads on one rank of an attention whose value head may be as wide as query/key's or not.
#[derive(Clone, Debug)]
pub struct VarlenAttentionHeads {
    pub query_heads: Dim,
    pub kv_heads: Dim,
    pub head_dim: Dim,
    pub value_head_dim: Dim,
}

/// Writes the iteration's new keys and values to the paged KV cache → L1 `kv_cache_append`. The config has no separate value head
/// width when it equals the key's.
pub fn kv_cache_append(name: &str, key: Tensor, value: Tensor, heads: &VarlenAttentionHeads, cache: &PagedKvCache) {
    let key_info = dsl::tensor_info(key);
    let value_info = dsl::tensor_info(value);
    assert_eq!(key_info.last_fixed_dimension().get(), heads.kv_heads.get() * heads.head_dim.get(), "{name}: key must be kv_heads·head_dim wide");
    assert_eq!(value_info.last_fixed_dimension().get(), heads.kv_heads.get() * heads.value_head_dim.get(), "{name}: value must be kv_heads·value_head_dim wide");
    assert_eq!(key_info.shape[0], value_info.shape[0], "{name}: key and value must have the same row count");
    let op_description = KvCacheAppend {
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

/// The physical layout of the paged KV cache, as the reader sees it.
#[derive(Clone, Debug)]
pub struct VarlenKvCache {
    pub dtype: DType,
    pub page_size: u32,
    pub layout: String,
    pub max_model_len: u32,
}

/// FA3's variable-length causal attention, bf16 out. page_size is the tokens of a KV page; graph_tokens is the longest step the
/// deployment replays as a CUDA graph, decodes and prefill together, which decides the split count the engine passes.
pub fn fa3_varlen_attention(name: &str, query: Tensor, heads: &AttentionHeads, kv_dtype: DType, page_size: u32, graph_tokens: u32) -> Tensor {
    let query_info = dsl::tensor_info(query);
    assert_eq!(query_info.last_fixed_dimension().get(), heads.query_heads.get() * heads.head_dim.get(), "{name}: query must be query_heads·head_dim wide");
    let op_description = Fa3VarlenAttention {
        config: Fa3VarlenAttentionKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            page_size,
            q_dtype: query_info.dtype,
            kv_dtype,
            graph_tokens,
        },
    };
    let output = NewOutput { name: format!("{name}.output"), shape: query_info.shape.clone(), dtype: DType::Bf16 };
    dsl::record_op(name, Box::new(op_description), vec![query], vec![output], vec![])[0]
}

/// FA4's variable-length attention. window 0 is global attention; sinks means a sliding window with attention sinks; cuda_graph
/// is whether the deployment captures CUDA graphs. uniform_decode_rows: the padded request count of the launch when every request
/// has a single query token, else 0.
pub fn varlen_attention(name: &str, query: Tensor, heads: &VarlenAttentionHeads, cache: &VarlenKvCache, window: u32, sinks: bool, cuda_graph: bool,
    uniform_decode_rows: RowCountSource) -> Tensor {
    let query_info = dsl::tensor_info(query);
    assert_eq!(query_info.last_fixed_dimension().get(), heads.query_heads.get() * heads.head_dim.get(), "{name}: query must be query_heads·head_dim wide");
    let op_description = Fa4VarlenAttention {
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

/// Variable-length attention with a relative position bias on the logits. relative is each query head's position features [rows,
/// query_heads·d_rel], relative_extent is the distance the bias covers, and is_local marks sliding-window layers.
/// uniform_decode_rows is as in [`varlen_attention`].
pub fn rel_bias_attention(name: &str, query: Tensor, relative: Tensor, heads: &VarlenAttentionHeads, cache: &VarlenKvCache, is_local: bool, relative_extent: u32,
    uniform_decode_rows: RowCountSource) -> Tensor {
    let query_info = dsl::tensor_info(query);
    assert_eq!(query_info.last_fixed_dimension().get(), heads.query_heads.get() * heads.head_dim.get(), "{name}: query must be query_heads·head_dim wide");
    assert_eq!(heads.value_head_dim.get(), heads.head_dim.get(), "{name}: this kernel's value heads are as wide as its key heads");
    let op_description = RelBiasAttention {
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

/// Each request's (query rows, context length): prefill chunks first, then decode.
fn query_context_pairs(batch: &IterationBatch) -> Vec<(u32, u32)> {
    let prefills = batch.prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| (appended_tokens, prefix_tokens + appended_tokens));
    prefills.chain(batch.decode_requests.iter().map(|request| (request.query_len, request.kv_len))).collect()
}

#[derive(Clone, Debug)]
struct KvCacheAppend {
    config: KvCacheAppendKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for KvCacheAppend {
    type Spec = KvCacheAppendSpec;

    fn config(&self) -> &KvCacheAppendKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> KvCacheAppendKernelInput {
        let rows = batch.resolve_row_count(self.row_count_source);
        KvCacheAppendKernelInput { num_tokens: rows }
    }
}

#[derive(Clone, Debug)]
struct Fa3VarlenAttention {
    config: Fa3VarlenAttentionKernelConfig,
}

impl SingleKernelOp for Fa3VarlenAttention {
    type Spec = Fa3VarlenAttentionSpec;

    fn config(&self) -> &Fa3VarlenAttentionKernelConfig {
        &self.config
    }
    /// FA3 takes its tiles in batch order. The running decodes come before the prompts admitted after them.
    fn input(&self, batch: &IterationBatch) -> Fa3VarlenAttentionKernelInput {
        let mut query_context_pairs = query_context_pairs(batch);
        query_context_pairs.rotate_left(batch.prefill_chunk_pairs.len());
        Fa3VarlenAttentionKernelInput { query_context_pairs }
    }
}

#[derive(Clone, Debug)]
struct Fa4VarlenAttention {
    config: Fa4VarlenAttentionKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for Fa4VarlenAttention {
    type Spec = Fa4VarlenAttentionSpec;

    fn config(&self) -> &Fa4VarlenAttentionKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> Fa4VarlenAttentionKernelInput {
        let rows = batch.resolve_row_count(self.row_count_source);
        Fa4VarlenAttentionKernelInput { query_context_pairs: query_context_pairs(batch), padded_requests: rows }
    }
}

#[derive(Clone, Debug)]
struct RelBiasAttention {
    config: RelBiasAttentionKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for RelBiasAttention {
    type Spec = RelBiasAttentionSpec;

    fn config(&self) -> &RelBiasAttentionKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> RelBiasAttentionKernelInput {
        let rows = batch.resolve_row_count(self.row_count_source);
        RelBiasAttentionKernelInput { query_context_pairs: query_context_pairs(batch), padded_requests: rows }
    }
}

