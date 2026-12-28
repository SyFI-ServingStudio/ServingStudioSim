//! 稀疏 GQA：indexer 给每行挑出要看的 token 组，attention 只看这些组 → 现有的复合 L2 op `SparseGqaIndexerOp`（prepare、decode / prefill
//! logits、top-k、展开）和 `SparseGqaAttentionOp`（KV 写入、输出清零、一次覆盖全部行的稀疏 attention）。
//!
//! 请求取当前批次的 `prefill_chunk_pairs` 和 `decode_requests`；每个 decode 请求固定跑 [`SparseGqaDecode::query_len`] 行，行数更少的
//! 请求由部署归进 prefill。谓词不成立时按两个 L2 op 的 `plan` 构造 Input，写零，不求时。

use crate::unison::op::compound::sparse_gqa::{SparseGqaAttentionPlan, plan as attention_plan};
use crate::unison::op::compound::sparse_gqa_indexer::{TopkBackend, plan as indexer_plan};
use crate::unison::op::compound::sparse_gqa::{SparseGqaAttentionOp, SparseGqaAttentionOpConfig, SparseGqaAttentionOpInput, SparseGqaAttentionOpResolved};
use crate::unison::op::compound::sparse_gqa_indexer::{SparseGqaIndexerOp, SparseGqaIndexerOpConfig, SparseGqaIndexerOpInput, SparseGqaIndexerOpResolved};
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    ElementwiseKernelInput, ElementwiseSpec, KvCacheAppendKernelInput, KvCacheAppendSpec, SparseGqaPagedAttentionSpec, SparseIndexExpandKernelInput, SparseIndexExpandSpec,
    SparseIndexerLogitsDecodeKernelInput, SparseIndexerLogitsDecodeSpec, SparseIndexerLogitsPrefillSpec, SparseIndexerPrepareKernelInput, SparseIndexerPrepareSpec, SparseIndexerTopkSpec,
};
use crate::timing::slot_input::{SparseGqaAttentionLog, SparseIndexerTopkLog};
use crate::timing::{AttnPrefillLog, BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, LeafMetrics, PerfApiBridge};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{AttentionHeads, BuiltOp, OpDescription, PagedKvCache};

/// decode 请求的发射约定。
#[derive(Clone, Copy, Debug)]
pub struct SparseGqaDecode {
    /// 每个 decode 请求的 query 行数（投机验证是 1 + draft 数）。
    pub query_len: u32,
    /// 引擎最长的 decode query；一步里有更长的 query 时 attention 换用 prefill 的发射表。
    pub longest_query_len: u32,
    /// indexer 的 decode 发射覆盖的请求数（整图重放时含补齐的请求）。
    pub launched_requests: RowCountSource,
}

/// indexer 的结构和部署约定。
#[derive(Clone, Debug)]
pub struct SparseGqaIndexer {
    pub query_heads: u32,
    pub head_dim: u32,
    /// 几个 token 的 key 压成一个。
    pub compress_ratio: u32,
    /// 每行选出的 token 数。
    pub token_topk: u32,
    pub max_position_embeddings: u32,
    pub max_model_len: u32,
    pub kv_block_size: u32,
    /// 压缩后的 key 在 cache 里的 dtype。
    pub cache_dtype: DType,
    /// 行数少时用的 cooperative top-k；平台没有这个 kernel 时为空。和常规 top-k 是同一个 L1 kind，部署的 backend 表给常规的那个。
    pub cooperative_topk_backends: Vec<&'static str>,
}

/// 给每行选出 token_topk 个 token。query_key 是 [rows, (query_heads + 1)·head_dim]（key 只有一个头），
/// raw_key_ring 是每请求留着、还没凑满一组的原始 key [Requests, ring, head_dim]（原地更新）。返回 token 下标 [rows, token_topk]
/// （int32，借 Fp32 表示 4 字节）。
pub fn sparse_gqa_indexer(name: &str, query_key: Tensor, raw_key_ring: Tensor, indexer: &SparseGqaIndexer, decode: SparseGqaDecode) -> Tensor {
    let info = dsl::tensor_info(query_key);
    assert_eq!(info.last_fixed_dimension().get(), (indexer.query_heads + 1) * indexer.head_dim, "{name}: 输入宽度应为 (query_heads + 1)·head_dim");
    let resolved = SparseGqaIndexerOp::resolve_config(&SparseGqaIndexerOpConfig {
        gpu_name: dsl::gpu_name(),
        num_heads: indexer.query_heads,
        head_dim: indexer.head_dim,
        compress_ratio: indexer.compress_ratio,
        token_topk: indexer.token_topk,
        ring_size: dsl::tensor_info(raw_key_ring).shape[1].fixed().get(),
        decode_query_len: decode.query_len,
        max_position_embeddings: indexer.max_position_embeddings,
        max_model_len: indexer.max_model_len,
        kv_block_size: indexer.kv_block_size,
        input_dtype: info.dtype,
        cache_dtype: indexer.cache_dtype,
        prepare_backends: Vec::new(),
        logits_decode_backends: Vec::new(),
        logits_prefill_backends: Vec::new(),
        topk_backends: Vec::new(),
        cooperative_topk_backends: indexer.cooperative_topk_backends.clone(),
        expand_backends: Vec::new(),
    });
    let op_description = SparseGqaIndexerOpDescription { resolved, row_count_source: info.row_count_source(), launched_requests: decode.launched_requests };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), Extent::Fixed(Dim::from(indexer.token_topk))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), vec![query_key, raw_key_ring], vec![output], vec![raw_key_ring])[0]
}

/// 把新 token 的 key/value 写进 KV cache，再让每行只看 selection 选出的 token。一次发射覆盖全部行。输出缓冲有 output_rows 行
/// （图里补齐后的行数），先整块清零。返回 [output_rows, query_heads·head_dim]。
#[allow(clippy::too_many_arguments)]
pub fn sparse_gqa_attention(name: &str, query: Tensor, key: Tensor, value: Tensor, selection: Tensor, heads: &AttentionHeads, cache: &PagedKvCache, compress_ratio: u32,
    output_rows: RowCountSource, decode: SparseGqaDecode) -> Tensor {
    let info = dsl::tensor_info(query);
    let query_width = heads.query_heads.clone() * heads.head_dim.clone();
    let kv_width = heads.kv_heads.get() * heads.head_dim.get();
    assert_eq!((query.last_dim().get(), key.last_dim().get(), value.last_dim().get()), (query_width.get(), kv_width, kv_width), "{name}: query / key / value 的宽度应为头数·head_dim");
    let resolved = SparseGqaAttentionOp::resolve_config(&SparseGqaAttentionOpConfig {
        gpu_name: dsl::gpu_name(),
        num_q_heads: heads.query_heads.get(),
        num_kv_heads: heads.kv_heads.get(),
        head_dim: heads.head_dim.get(),
        token_topk: selection.last_dim().get(),
        compress_ratio,
        kv_block_size: cache.block_size,
        decode_query_len: decode.query_len,
        max_decode_query_len: decode.longest_query_len,
        activation_dtype: info.dtype,
        kv_dtype: cache.dtype,
        kv_append_backends: Vec::new(),
        zero_fill_backends: Vec::new(),
        attention_backends: Vec::new(),
    });
    assert_eq!((&resolved.kv_append.cache_layout, &resolved.kv_append.scale_granularity), (&cache.layout, &cache.scale_granularity), "{name}: 这个 L2 op 只有一种 KV cache 布局");
    let op_description = SparseGqaAttentionOpDescription { resolved, row_count_source: info.row_count_source(), output_rows };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(output_rows), Extent::Fixed(query_width)], dtype: info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![query, key, value, selection], vec![output], vec![])[0]
}

struct SparseGqaIndexerOpDescription {
    resolved: SparseGqaIndexerOpResolved,
    row_count_source: RowCountSource,
    launched_requests: RowCountSource,
}

impl OpDescription for SparseGqaIndexerOpDescription {
    fn fold_key(&self) -> String {
        format!("sparse_gqa_indexer {:?} rows={:?} launched_requests={:?}", self.resolved, self.row_count_source, self.launched_requests)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut resolved = self.resolved.clone();
        resolved.prepare.backends = backend_defaults.backends_for::<SparseIndexerPrepareSpec>(call_name, resolved.prepare.compute_dtype())?;
        resolved.logits_decode.backends = backend_defaults.backends_for::<SparseIndexerLogitsDecodeSpec>(call_name, resolved.logits_decode.compute_dtype())?;
        resolved.logits_prefill.backends = backend_defaults.backends_for::<SparseIndexerLogitsPrefillSpec>(call_name, resolved.logits_prefill.compute_dtype())?;
        for topk in [&mut resolved.topk_decode, &mut resolved.topk_prefill] {
            topk.backends = backend_defaults.backends_for::<SparseIndexerTopkSpec>(call_name, topk.compute_dtype())?;
        }
        resolved.expand.backends = backend_defaults.backends_for::<SparseIndexExpandSpec>(call_name, resolved.expand.compute_dtype())?;
        Ok(Box::new(BuiltSparseGqaIndexerOp {
            op: SparseGqaIndexerOp::build(name, resolved.clone(), bridge)?,
            resolved,
            row_count_source: self.row_count_source,
            launched_requests: self.launched_requests,
        }))
    }
}

struct BuiltSparseGqaIndexerOp {
    op: SparseGqaIndexerOp,
    resolved: SparseGqaIndexerOpResolved,
    row_count_source: RowCountSource,
    launched_requests: RowCountSource,
}

impl BuiltOp for BuiltSparseGqaIndexerOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.op.compile(builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = SparseGqaIndexerOpInput {
            num_rows: batch.resolve_row_count(self.row_count_source),
            decode_requests: batch.resolve_row_count(self.launched_requests),
            decode_kv_lens: batch.decode_kv_lens(),
            prefill_chunks: batch.prefill_chunk_pairs.clone(),
        };
        if active {
            return self.op.eval(&input, evaluator);
        }
        // slot 的顺序和 Input 照 SparseGqaIndexerOp::eval。
        let has_cooperative_topk = self.resolved.cooperative_topk_decode.is_some();
        let plan = indexer_plan(&self.resolved, &input, has_cooperative_topk);
        let (batch_size, num_keys) = plan.logits_decode.unwrap_or((0, 0));
        evaluator.push(LeafMetrics::ZERO, || SparseIndexerPrepareKernelInput { num_tokens: plan.rows }.into());
        evaluator.push(LeafMetrics::ZERO, || SparseIndexerLogitsDecodeKernelInput { batch_size, num_keys, logits_width: self.resolved.logits_width }.into());
        evaluator.push(LeafMetrics::ZERO, || AttnPrefillLog { prefill_chunk_pairs: plan.prefill_chunks.clone() }.into());
        for backend in [has_cooperative_topk.then_some(TopkBackend::Cooperative), Some(TopkBackend::Persistent)].into_iter().flatten() {
            evaluator.push(LeafMetrics::ZERO, || {
                let decode = plan.decode_topk.filter(|(chosen, _)| *chosen == backend).map(|(_, cell)| (cell.batch, cell.context));
                let prefill = plan.prefill_topk.iter().filter(|(chosen, _)| *chosen == backend).flat_map(|(_, cells)| cells).map(|cell| (cell.batch, cell.context)).collect();
                SparseIndexerTopkLog { decode, prefill }.into()
            });
        }
        evaluator.push(LeafMetrics::ZERO, || SparseIndexExpandKernelInput { num_rows: plan.rows }.into());
    }
}

struct SparseGqaAttentionOpDescription {
    resolved: SparseGqaAttentionOpResolved,
    row_count_source: RowCountSource,
    output_rows: RowCountSource,
}

impl OpDescription for SparseGqaAttentionOpDescription {
    fn fold_key(&self) -> String {
        format!("sparse_gqa_attention {:?} rows={:?} output_rows={:?}", self.resolved, self.row_count_source, self.output_rows)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut resolved = self.resolved.clone();
        resolved.kv_append.backends = backend_defaults.backends_for::<KvCacheAppendSpec>(call_name, resolved.kv_append.compute_dtype())?;
        resolved.out_zero.backends = backend_defaults.backends_for::<ElementwiseSpec>(call_name, resolved.out_zero.compute_dtype())?;
        for attention in [&mut resolved.attn_uniform, &mut resolved.attn_prefill_cfg] {
            attention.backends = backend_defaults.backends_for::<SparseGqaPagedAttentionSpec>(call_name, attention.compute_dtype())?;
        }
        Ok(Box::new(BuiltSparseGqaAttentionOp {
            op: SparseGqaAttentionOp::build(name, resolved.clone(), bridge)?,
            resolved,
            row_count_source: self.row_count_source,
            output_rows: self.output_rows,
        }))
    }
}

struct BuiltSparseGqaAttentionOp {
    op: SparseGqaAttentionOp,
    resolved: SparseGqaAttentionOpResolved,
    row_count_source: RowCountSource,
    output_rows: RowCountSource,
}

impl BuiltOp for BuiltSparseGqaAttentionOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.op.compile(builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        let input = SparseGqaAttentionOpInput {
            output_rows: batch.resolve_row_count(self.output_rows),
            append_rows: rows,
            attention_rows: rows,
            prefill_chunks: batch.prefill_chunk_pairs.clone(),
            decode_kv_lens: batch.decode_kv_lens(),
        };
        if active {
            return self.op.eval(&input, evaluator);
        }
        // slot 的顺序和 Input 照 SparseGqaAttentionOp::eval。
        let SparseGqaAttentionPlan { append_rows, output_rows, attention_rows, context_groups, .. } = attention_plan(&self.resolved, &input);
        evaluator.push(LeafMetrics::ZERO, || KvCacheAppendKernelInput { num_tokens: append_rows }.into());
        evaluator.push(LeafMetrics::ZERO, || ElementwiseKernelInput { num_tokens: output_rows }.into());
        for _launch_table in ["uniform", "prefill"] {
            evaluator.push(LeafMetrics::ZERO, || SparseGqaAttentionLog { num_rows: attention_rows, context_groups }.into());
        }
    }
}
