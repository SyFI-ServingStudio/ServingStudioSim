//! DSA 训练（CP，all-gather KV）的 op 签名：本地 query × 全序列 key。
//!
//! - `indexer_train` → 推理的 L1 `dsa_mqa_logits_prefill` + `dsa_topk_prefill`（两个 slot），只有 forward；
//! - `sparse_mla_train_forward` → 推理的 L1 `dsa_sparse_mla_attention`（MQA 形式，latent KV 在各头间共享）；
//! - `sparse_mla_train_backward` → 新契约 L1 `dsa_sparse_mla_train_backward`；
//! - `batched_gemm_backward` → dgrad 复用 L1 `batched_gemm`（n、k 对调），wgrad 借 L1 `gemm_wgrad`。
//!
//! 推理的 `op::dsa::prefill_indexer` / `kpool_sparse_mla` 从批次的 prefill 列表和 KV cache 推 Input，训练批次没有这些
//! （一条长序列按 CP zigzag 切到各 rank），所以另写签名：query 数是本地 token 数，key 数由全序列长度推出。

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

/// Sim 的 DType 没有 int32：下标借 Fp32 表示每个 4 字节。
const INDEX_STANDIN_DTYPE: DType = DType::Fp32;

// ───────────────────────── indexer ─────────────────────────

/// 训练 indexer 的形状：池化的 key（每 tokens_per_pool 个 token 一个池），top-k 在池上选。
#[derive(Clone, Debug)]
pub struct TrainIndexer {
    pub index_heads: Dim,
    pub index_head_dim: Dim,
    pub index_topk: u32,
    pub tokens_per_pool: u32,
    /// 全序列长度。
    pub sequence_length: u32,
    pub context_parallel_size: u32,
}

impl TrainIndexer {
    pub fn selected_pool_count(&self) -> u32 {
        self.index_topk / self.tokens_per_pool
    }
}

/// 位置 0..count 的每个 query 能看到的池数之和（照抄 `op::dsa` 里推理 indexer 的同名私有函数）。
fn pool_prefix_sum(count: u32, tokens_per_pool: u32) -> u64 {
    let (count, kpool) = (u64::from(count), u64::from(tokens_per_pool));
    let (whole_pools, remainder) = (count / kpool, count % kpool);
    kpool * whole_pools * whole_pools.saturating_sub(1) / 2 + whole_pools * (remainder + 1)
}

/// 一个 rank 的 indexer launch 的 (query 数, key 数)。zigzag 下各 rank 的因果 (query, 池) 对数相同，等于全序列的
/// 总数 / cp；按每行多看一个 key 的 `single_causal_tail` 三角形折成等效的 key 数：key = (2·对数 + Q·(Q − 1)) / (2·Q)。
/// 近似：整个 rank 一次 launch（推理按 512 MB logits 预算分块，训练框架的分块待查）。
fn indexer_launch(batch: &IterationBatch, row_count_source: RowCountSource, indexer: &TrainIndexer) -> (u32, u32) {
    let query_count = u64::from(batch.resolve_row_count(row_count_source));
    let pairs_per_rank = pool_prefix_sum(indexer.sequence_length, indexer.tokens_per_pool) / u64::from(indexer.context_parallel_size);
    let key_count = (2 * pairs_per_rank + query_count * (query_count - 1)).div_ceil(2 * query_count);
    (query_count as u32, u32::try_from(key_count.max(query_count)).expect("indexer key 数超过 u32"))
}

/// 训练的 indexer（forward，不回传梯度）：本地 query [Tokens, heads·head_dim] 和每头权重 [Tokens, heads] fp32 在
/// all-gather 来的全序列池化 key 上打分（`{name}.mqa_logits_prefill`），每行取 top 池（`{name}.topk_prefill`）。
/// 返回选中的池下标 [Tokens, index_topk / tokens_per_pool]。
///
/// indexer 第一版只有 forward：DeepSeek V3.2 的 indexer 用单独的 KL 损失（对齐主 attention 分布）训练，GLM-5.3 的
/// 训练配方待查；这里既没有 KL 损失，也没有 indexer 参数的梯度。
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

// ───────────────────────── 稀疏 MLA ─────────────────────────

/// 训练稀疏 MLA 的形状（MQA 形式：一个 latent KV 头，query 在 latent 空间）。
#[derive(Clone, Debug)]
pub struct TrainSparseMla {
    pub heads: Dim,
    pub latent_dim: Dim,
    pub rope_dim: Dim,
    /// 下标表的宽度（推理的页表宽度 2176）。
    pub selected_k: u32,
    pub index_topk: u32,
    pub tokens_per_pool: u32,
    pub softmax_scale_denominator: u32,
    /// 全序列长度。
    pub sequence_length: u32,
}

impl TrainSparseMla {
    /// 每个 query 实际读的 key 数：index_topk 个池展开后的 token，加上尾部不满的池（上限 index_topk + tokens_per_pool − 1）。
    pub fn keys_per_query(&self) -> u32 {
        self.index_topk + self.tokens_per_pool - 1
    }
}

/// 训练的稀疏 MLA forward：本地 latent query [Tokens, heads·latent] 只读 token_indices [Tokens, keys_per_query] 选中的
/// 全序列 latent KV（gathered_kv [sequence_length, latent]，all-gather 来的）。→ L1 `dsa_sparse_mla_attention`，
/// `PooledUniformFull` 形状：每行读满 index_topk + tokens_per_pool − 1 个 key。
/// 近似：位置小于 index_topk 的 query 实际读得更少（因果），序列远长于 index_topk 时可忽略（131072 里不到 2%）。
/// 返回 (输出 [Tokens, heads·latent]，logsumexp [Tokens, heads] fp32，存给 backward)。
pub fn sparse_mla_train_forward(name: &str, query: Tensor, gathered_kv: Tensor, token_indices: Tensor, attention: &TrainSparseMla) -> (Tensor, Tensor) {
    let query_info = dsl::tensor_info(query);
    assert_eq!(query_info.last_fixed_dimension().get(), attention.heads.get() * attention.latent_dim.get(), "{name}: query 宽度应为 heads·latent");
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
            // 下标分布照推理的约定字符串。cache 布局：训练是连续的 bf16 latent（token 主序、一个 MQA 头、无 rope 的 512 维），
            // 没有页表，即 FlashMLA sparse forward（vllm_flashmla_bf16，d_qk 512）读的布局。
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

/// 训练的稀疏 MLA backward → 新契约 L1 `dsa_sparse_mla_train_backward`。读输出梯度、forward 的 latent query、全序列
/// latent KV、下标、输出和 logsumexp；返回 (latent query 的梯度 [Tokens, heads·latent]，全序列 latent KV 的梯度
/// [sequence_length, latent] fp32，之后在 CP 组内 reduce-scatter 回各 rank)。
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

// ───────────────────────── 按头 batched gemm 的 backward ─────────────────────────

/// MLA 的 q absorb / v up（`op::dsa::batched_gemm`：input [rows, heads·k] · weight[heads, n, k]ᵀ）的 backward：
/// - dgrad `{name}.dgrad`：output_grad [rows, heads·n] · weight → [rows, heads·k]。复用 L1 `batched_gemm`，n、k 对调
///   （flops 相同；布局从 NT 换成 NN，没有单独测）。
/// - wgrad `{name}.wgrad`：每头 weight_grad[n, k] = output_gradᵀ · input，写进新的 fp32 [heads, n, k]。借 L1
///   `gemm_wgrad`（n = heads·n、k = k、m = 行数：flops 相同，但真实是 heads 个小 gemm，input 每头只读自己那段）。
///
/// 返回 (input_grad, weight_grad)。
pub fn batched_gemm_backward(name: &str, output_grad: Tensor, input: Tensor, weight: Tensor) -> (Tensor, Tensor) {
    let gradient_info = dsl::tensor_info(output_grad);
    let weight_info = dsl::tensor_info(weight);
    let [heads, output_columns, inner_dimension] = match weight_info.shape.as_slice() {
        [heads, output_columns, inner_dimension] => [heads.fixed().clone(), output_columns.fixed().clone(), inner_dimension.fixed().clone()],
        _ => panic!("{name}: {} 应为 [heads, n, k]", weight_info.name),
    };
    assert_eq!(gradient_info.last_fixed_dimension().get(), heads.get() * output_columns.get(), "{name}: 输出梯度的宽度应为 heads·n");
    assert_eq!(dsl::tensor_info(input).last_fixed_dimension().get(), heads.get() * inner_dimension.get(), "{name}: 输入的宽度应为 heads·k");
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
