//! Op signatures for DSA training (CP, all-gathered KV): local queries × full-sequence keys.
//!
//! - `indexer_train` → the inference L1 `dsa_mqa_logits_prefill` + `dsa_topk_prefill` (two slots), forward only;
//! - `sparse_mla_train_forward` → the inference L1 `dsa_sparse_mla_attention` (MQA form, latent KV shared by the heads);
//! - `sparse_mla_train_backward` → its own L1 `dsa_sparse_mla_train_backward`;
//! - `batched_gemm_backward` → dgrad reuses L1 `batched_gemm` (n and k swapped), wgrad borrows L1 `gemm_wgrad`.
//!
//! Inference's `op::dsa::prefill_indexer` / `kpool_sparse_mla` derive their Input from the batch's prefill list and KV cache, which a
//! training batch lacks (one long sequence sharded over ranks by CP zigzag). Hence separate signatures: queries are the local tokens, keys
//! follow from the sequence length.

use crate::timing::bridge::DType;
use crate::timing::kernels::dsa_sparse_mla_attention::ValidCountsPattern;
use crate::timing::kernels::{
    BatchedGemmKernel, BatchedGemmKernelConfig, BatchedGemmKernelInput, BatchedGemmSpec, DsaMqaLogitsPrefillKernel, DsaMqaLogitsPrefillKernelConfig,
    DsaMqaLogitsPrefillKernelInput, DsaMqaLogitsPrefillSpec, DsaSparseMlaAttentionKernel, DsaSparseMlaAttentionKernelConfig,
    DsaSparseMlaAttentionKernelInput, DsaSparseMlaAttentionSpec, DsaSparseMlaTrainBackwardKernel, DsaSparseMlaTrainBackwardKernelConfig,
    DsaSparseMlaTrainBackwardKernelInput, DsaSparseMlaTrainBackwardSpec, DsaTopkPrefillKernel, DsaTopkPrefillKernelConfig, DsaTopkPrefillKernelInput,
    DsaTopkPrefillSpec, GemmWgradKernel, GemmWgradKernelConfig, GemmWgradKernelInput, GemmWgradSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};

/// The Sim's DType has no int32: Fp32 stands in for an index's 4 bytes.
const INDEX_STANDIN_DTYPE: DType = DType::Fp32;

// ───────────────────────── indexer ─────────────────────────

/// Shape of the training indexer: pooled keys (one pool per tokens_per_pool tokens), with top-k over pools.
#[derive(Clone, Debug)]
pub struct TrainIndexer {
    pub index_heads: Dim,
    pub index_head_dim: Dim,
    pub index_topk: u32,
    pub tokens_per_pool: u32,
    /// Full sequence length.
    pub sequence_length: u32,
    pub context_parallel_size: u32,
}

impl TrainIndexer {
    pub fn selected_pool_count(&self) -> u32 {
        self.index_topk / self.tokens_per_pool
    }
}

/// Total pools visible to the queries at positions 0..count (the same formula as the private function of this name in `op::dsa`).
fn pool_prefix_sum(count: u32, tokens_per_pool: u32) -> u64 {
    let (count, kpool) = (u64::from(count), u64::from(tokens_per_pool));
    let (whole_pools, remainder) = (count / kpool, count % kpool);
    kpool * whole_pools * whole_pools.saturating_sub(1) / 2 + whole_pools * (remainder + 1)
}

/// (queries, keys) of one rank's indexer launch. Under zigzag every rank has the same number of causal (query, pool) pairs, the full
/// sequence's total / cp; it is folded into an equivalent key count on the `single_causal_tail` triangle, where each row sees one more key:
/// keys = (2·pairs + Q·(Q − 1)) / (2·Q). Approximation: one launch per rank (inference chunks by a 512 MB logits budget; the training
/// framework's chunking is unverified).
fn indexer_launch(batch: &IterationBatch, row_count_source: RowCountSource, indexer: &TrainIndexer) -> (u32, u32) {
    let query_count = u64::from(batch.resolve_row_count(row_count_source));
    let pairs_per_rank = pool_prefix_sum(indexer.sequence_length, indexer.tokens_per_pool) / u64::from(indexer.context_parallel_size);
    let key_count = (2 * pairs_per_rank + query_count * (query_count - 1)).div_ceil(2 * query_count);
    (query_count as u32, u32::try_from(key_count.max(query_count)).expect("indexer key count exceeds u32"))
}

/// The training indexer (forward, no gradient): local queries [Tokens, heads·head_dim] and per-head weights [Tokens, heads] fp32 score the
/// all-gathered full-sequence pooled keys (`{name}.mqa_logits_prefill`), then each row takes its top pools (`{name}.topk_prefill`). Returns
/// the selected pool indices [Tokens, index_topk / tokens_per_pool].
///
/// Forward only for now: DeepSeek V3.2 trains its indexer with a separate KL loss (matching the main attention distribution), and GLM-5.3's
/// training recipe is unverified; neither the KL loss nor gradients of the indexer parameters are modeled here.
pub fn indexer_train(name: &str, query: Tensor, weights: Tensor, gathered_keys: Tensor, indexer: &TrainIndexer) -> Tensor {
    let query_info = dsl::tensor_info(query);
    let op_description = TrainIndexerOpDescription {
        logits: DsaMqaLogitsPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_sequences: 1,
            num_heads: indexer.index_heads.clone(),
            head_dim: indexer.index_head_dim.clone(),
            q_dtype: query_info.dtype,
            k_dtype: dsl::tensor_info(gathered_keys).dtype,
            k_scale_dtype: DType::Fp32,
            weight_dtype: dsl::tensor_info(weights).dtype,
            output_dtype: DType::Fp32,
            span_mode: "single_causal_tail".into(),
            clean_logits: false,
            queries_per_key: None,
        },
        topk: DsaTopkPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_sequences: 1,
            top_k: indexer.selected_pool_count(),
            logits_dtype: DType::Fp32,
            index_dtype: "int32".into(),
            span_mode: "single_causal_tail".into(),
            queries_per_key: None,
        },
        row_count_source: query_info.row_count_source(),
        indexer: indexer.clone(),
    };
    let output = NewOutput {
        name: format!("{name}.selected_pools"),
        shape: vec![query_info.shape[0].clone(), Extent::Fixed(Dim::lit(indexer.selected_pool_count()))],
        dtype: INDEX_STANDIN_DTYPE,
    };
    dsl::record_op(name, Box::new(op_description), vec![query, weights, gathered_keys], vec![output], vec![])[0]
}

struct TrainIndexerOpDescription {
    logits: DsaMqaLogitsPrefillKernelConfig,
    topk: DsaTopkPrefillKernelConfig,
    row_count_source: RowCountSource,
    indexer: TrainIndexer,
}

impl OpDescription for TrainIndexerOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_train_indexer {:?} {:?} rows={:?} {:?}", self.logits, self.topk, self.row_count_source, self.indexer)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let logits_name = format!("{name}.mqa_logits_prefill");
        let topk_name = format!("{name}.topk_prefill");
        let mut logits_config = self.logits.clone();
        logits_config.backends = backend_defaults.backends_for::<DsaMqaLogitsPrefillSpec>(call_name, logits_config.compute_dtype())?;
        let mut topk_config = self.topk.clone();
        topk_config.backends = backend_defaults.backends_for::<DsaTopkPrefillSpec>(call_name, topk_config.compute_dtype())?;
        Ok(Box::new(BuiltTrainIndexerOp {
            logits_kernel: DsaMqaLogitsPrefillKernel::build(logits_name.clone(), logits_config, bridge)?,
            logits_name,
            topk_kernel: DsaTopkPrefillKernel::build(topk_name.clone(), topk_config, bridge)?,
            topk_name,
            row_count_source: self.row_count_source,
            indexer: self.indexer.clone(),
        }))
    }
}

struct BuiltTrainIndexerOp {
    logits_name: String,
    logits_kernel: DsaMqaLogitsPrefillKernel,
    topk_name: String,
    topk_kernel: DsaTopkPrefillKernel,
    row_count_source: RowCountSource,
    indexer: TrainIndexer,
}

impl BuiltOp for BuiltTrainIndexerOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            builder.leaf(self.logits_name.clone(), self.logits_kernel.kind(), self.logits_kernel.describe_config()),
            builder.leaf(self.topk_name.clone(), self.topk_kernel.kind(), self.topk_kernel.describe_config()),
        ])
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let (num_queries, num_keys) = indexer_launch(batch, self.row_count_source, &self.indexer);
        eval_atomic_op(&self.logits_kernel, DsaMqaLogitsPrefillKernelInput { num_queries, num_keys }, active, evaluator);
        eval_atomic_op(&self.topk_kernel, DsaTopkPrefillKernelInput { num_queries, num_keys }, active, evaluator);
    }
}

// ───────────────────────── Sparse MLA ─────────────────────────

/// Shape of the training sparse MLA (MQA form: one latent KV head, queries in latent space).
#[derive(Clone, Debug)]
pub struct TrainSparseMla {
    pub heads: Dim,
    pub latent_dim: Dim,
    pub rope_dim: Dim,
    /// Width of the index table (inference's page table width, 2176).
    pub selected_k: u32,
    pub index_topk: u32,
    pub tokens_per_pool: u32,
    pub softmax_scale_denominator: u32,
    /// Full sequence length.
    pub sequence_length: u32,
}

impl TrainSparseMla {
    /// Keys each query reads: the tokens of index_topk pools plus the incomplete tail pool (at most index_topk + tokens_per_pool − 1).
    pub fn keys_per_query(&self) -> u32 {
        self.index_topk + self.tokens_per_pool - 1
    }
}

/// Training sparse MLA forward: local latent queries [Tokens, heads·latent] read only the all-gathered full-sequence latent KV (gathered_kv
/// [sequence_length, latent]) that token_indices [Tokens, keys_per_query] selects → L1 `dsa_sparse_mla_attention`, `PooledUniformFull`
/// shape: every row reads all index_topk + tokens_per_pool − 1 keys. Approximation: queries at positions below index_topk really read fewer
/// (causal), negligible when the sequence is much longer than index_topk (under 2% at 131072). Returns (output [Tokens, heads·latent],
/// logsumexp [Tokens, heads] fp32, kept for backward).
pub fn sparse_mla_train_forward(name: &str, query: Tensor, gathered_kv: Tensor, token_indices: Tensor, attention: &TrainSparseMla) -> (Tensor, Tensor) {
    let query_info = dsl::tensor_info(query);
    assert_eq!(query_info.last_fixed_dimension().get(), attention.heads.get() * attention.latent_dim.get(), "{name}: query width should be heads·latent");
    let kv_info = dsl::tensor_info(gathered_kv);
    let op_description = SparseMlaTrainForwardOpDescription {
        config: DsaSparseMlaAttentionKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: attention.heads.clone(),
            num_kv_heads: Dim::lit(1),
            selected_k: attention.selected_k,
            latent_dim: attention.latent_dim.clone(),
            rope_dim: attention.rope_dim.clone(),
            value_dim: attention.latent_dim.clone(),
            softmax_scale_denominator: attention.softmax_scale_denominator,
            q_dtype: query_info.dtype,
            cache_dtype: kv_info.dtype,
            index_dtype: "int32".into(),
            output_dtype: query_info.dtype,
            valid_counts_pattern: ValidCountsPattern::PooledUniformFull { index_topk: attention.index_topk, index_kpool: attention.tokens_per_pool },
            // The index distribution uses inference's string. Cache layout: training has contiguous bf16 latents (token-major, one MQA
            // head, 512 dimensions without rope) and no page table, which is the layout FlashMLA sparse forward reads (vllm_flashmla_bf16,
            // d_qk 512).
            index_distribution: "unique_scattered_pages".into(),
            cache_layout: "token_major_mqa_bf16_latent".into(),
        },
        row_count_source: query_info.row_count_source(),
        sequence_length: attention.sequence_length,
    };
    let outputs = vec![
        NewOutput { name: format!("{name}.output"), shape: query_info.shape.clone(), dtype: query_info.dtype },
        NewOutput { name: format!("{name}.logsumexp"), shape: vec![query_info.shape[0].clone(), Extent::Fixed(attention.heads.clone())], dtype: DType::Fp32 },
    ];
    let written = dsl::record_op(name, Box::new(op_description), vec![query, gathered_kv, token_indices], outputs, vec![]);
    (written[0], written[1])
}

struct SparseMlaTrainForwardOpDescription {
    config: DsaSparseMlaAttentionKernelConfig,
    row_count_source: RowCountSource,
    sequence_length: u32,
}

impl OpDescription for SparseMlaTrainForwardOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_sparse_mla_attention {:?} rows={:?} sequence_length={}", self.config, self.row_count_source, self.sequence_length)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaSparseMlaAttentionSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaSparseMlaAttentionKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSparseMlaTrainForwardOp { name, kernel, row_count_source: self.row_count_source, sequence_length: self.sequence_length }))
    }
}

struct BuiltSparseMlaTrainForwardOp {
    name: String,
    kernel: DsaSparseMlaAttentionKernel,
    row_count_source: RowCountSource,
    sequence_length: u32,
}

impl BuiltOp for BuiltSparseMlaTrainForwardOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = DsaSparseMlaAttentionKernelInput { num_queries: batch.resolve_row_count(self.row_count_source), num_cache_tokens: self.sequence_length };
        eval_atomic_op(&self.kernel, input, active, evaluator);
    }
}

/// Training sparse MLA backward → L1 `dsa_sparse_mla_train_backward`. Reads the output gradient, forward's latent queries, full-sequence
/// latent KV, indices, output and logsumexp; returns (gradient of the latent queries [Tokens, heads·latent], gradient of the full-sequence
/// latent KV [sequence_length, latent] fp32, which is then reduce-scattered to the ranks of the CP group).
#[allow(clippy::too_many_arguments)]
pub fn sparse_mla_train_backward(name: &str, output_grad: Tensor, query: Tensor, gathered_kv: Tensor, token_indices: Tensor, output: Tensor,
    logsumexp: Tensor, attention: &TrainSparseMla) -> (Tensor, Tensor) {
    let query_info = dsl::tensor_info(query);
    dsl::expect_shape(name, output_grad, &dsl::tensor_info(output).shape);
    let kv_info = dsl::tensor_info(gathered_kv);
    let op_description = SparseMlaTrainBackwardOpDescription {
        config: DsaSparseMlaTrainBackwardKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: attention.heads.clone(),
            latent_dim: attention.latent_dim.clone(),
            rope_dim: attention.rope_dim.clone(),
            value_dim: attention.latent_dim.clone(),
            selected_k: attention.keys_per_query(),
            dtype: query_info.dtype,
        },
        row_count_source: query_info.row_count_source(),
        sequence_length: attention.sequence_length,
    };
    let outputs = vec![
        NewOutput { name: format!("{name}.query_grad"), shape: query_info.shape.clone(), dtype: query_info.dtype },
        NewOutput { name: format!("{name}.kv_grad"), shape: kv_info.shape.clone(), dtype: DType::Fp32 },
    ];
    let reads = vec![output_grad, query, gathered_kv, token_indices, output, logsumexp];
    let written = dsl::record_op(name, Box::new(op_description), reads, outputs, vec![]);
    (written[0], written[1])
}

struct SparseMlaTrainBackwardOpDescription {
    config: DsaSparseMlaTrainBackwardKernelConfig,
    row_count_source: RowCountSource,
    sequence_length: u32,
}

impl OpDescription for SparseMlaTrainBackwardOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_sparse_mla_train_backward {:?} rows={:?} sequence_length={}", self.config, self.row_count_source, self.sequence_length)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaSparseMlaTrainBackwardSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaSparseMlaTrainBackwardKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltSparseMlaTrainBackwardOp { name, kernel, row_count_source: self.row_count_source, sequence_length: self.sequence_length }))
    }
}

struct BuiltSparseMlaTrainBackwardOp {
    name: String,
    kernel: DsaSparseMlaTrainBackwardKernel,
    row_count_source: RowCountSource,
    sequence_length: u32,
}

impl BuiltOp for BuiltSparseMlaTrainBackwardOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = DsaSparseMlaTrainBackwardKernelInput { num_queries: batch.resolve_row_count(self.row_count_source), num_cache_tokens: self.sequence_length };
        eval_atomic_op(&self.kernel, input, active, evaluator);
    }
}

// ───────────────────────── Backward of the per-head batched gemm ─────────────────────────

/// Backward of MLA's q absorb / v up (`op::dsa::batched_gemm`: input [rows, heads·k] · weight[heads, n, k]ᵀ):
/// - dgrad `{name}.dgrad`: output_grad [rows, heads·n] · weight → [rows, heads·k]. Reuses L1 `batched_gemm` with n and k swapped
///   (same flops; the layout changes from NT to NN, which is not measured separately).
/// - wgrad `{name}.wgrad`: per head weight_grad[n, k] = output_gradᵀ · input, written to a new fp32 [heads, n, k]. Borrows L1 `gemm_wgrad`
///   (n = heads·n, k = k, m = rows: same flops, but really heads small gemms, each head reading only its part of input).
///
/// Returns (input_grad, weight_grad).
pub fn batched_gemm_backward(name: &str, output_grad: Tensor, input: Tensor, weight: Tensor) -> (Tensor, Tensor) {
    let gradient_info = dsl::tensor_info(output_grad);
    let weight_info = dsl::tensor_info(weight);
    let [heads, output_columns, inner_dimension] = match weight_info.shape.as_slice() {
        [heads, output_columns, inner_dimension] => [heads.fixed().clone(), output_columns.fixed().clone(), inner_dimension.fixed().clone()],
        _ => panic!("{name}: {} should be [heads, n, k]", weight_info.name),
    };
    assert_eq!(gradient_info.last_fixed_dimension().get(), heads.get() * output_columns.get(), "{name}: output gradient width should be heads·n");
    assert_eq!(dsl::tensor_info(input).last_fixed_dimension().get(), heads.get() * inner_dimension.get(), "{name}: input width should be heads·k");
    let row_count_source = gradient_info.row_count_source();
    let dgrad = BatchedGemmDgradOpDescription {
        config: BatchedGemmKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_batches: heads.clone(),
            n: inner_dimension.clone(),
            k: output_columns.clone(),
            dtype: weight_info.dtype,
        },
        row_count_source,
    };
    let input_grad = NewOutput {
        name: format!("{name}.dgrad.output"),
        shape: vec![gradient_info.shape[0].clone(), Extent::Fixed(heads.clone() * inner_dimension.clone())],
        dtype: gradient_info.dtype,
    };
    let input_grad = dsl::record_op(&format!("{name}.dgrad"), Box::new(dgrad), vec![output_grad, weight], vec![input_grad], vec![])[0];
    let wgrad = BatchedGemmWgradOpDescription {
        config: GemmWgradKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            n: heads.clone() * output_columns.clone(),
            k: inner_dimension.clone(),
            dtype: weight_info.dtype,
        },
        row_count_source,
    };
    let weight_grad = NewOutput {
        name: format!("{name}.wgrad.output"),
        shape: vec![Extent::Fixed(heads), Extent::Fixed(output_columns), Extent::Fixed(inner_dimension)],
        dtype: DType::Fp32,
    };
    let weight_grad = dsl::record_op(&format!("{name}.wgrad"), Box::new(wgrad), vec![output_grad, input], vec![weight_grad], vec![])[0];
    (input_grad, weight_grad)
}

struct BatchedGemmDgradOpDescription {
    config: BatchedGemmKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for BatchedGemmDgradOpDescription {
    fn fold_key(&self) -> String {
        format!("batched_gemm {:?} m={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<BatchedGemmSpec>(call_name, config.compute_dtype())?;
        let kernel = BatchedGemmKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltBatchedGemmDgradOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltBatchedGemmDgradOp {
    name: String,
    kernel: BatchedGemmKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltBatchedGemmDgradOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, BatchedGemmKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

struct BatchedGemmWgradOpDescription {
    config: GemmWgradKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for BatchedGemmWgradOpDescription {
    fn fold_key(&self) -> String {
        format!("gemm_wgrad {:?} m={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GemmWgradSpec>(call_name, config.compute_dtype())?;
        let kernel = GemmWgradKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltBatchedGemmWgradOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltBatchedGemmWgradOp {
    name: String,
    kernel: GemmWgradKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltBatchedGemmWgradOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, GemmWgradKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}
