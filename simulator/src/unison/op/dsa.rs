//! DSA kpool 稀疏 MLA attention 的 op 签名（GLM-5.3）。建模照搬 `worklet/glm53_dsa_attn_local.rs`。
//!
//! - `q_kv_rms_norm` → L1 `q_kv_rms_norm`；`batched_gemm` → L1 `batched_gemm`（MLA 的 q absorb / v up）；
//! - `indexer_head_weights` → L1 `gemm_fp32_output`（fp32 输入）；
//! - `pooled_index_cache_update` → L1 `dsa_pooled_index_cache_update`（decode 请求的池化 key 写进 indexer cache）；
//! - `paged_mqa_logits_decode` / `persistent_topk_decode` → 对应的 decode L1；
//! - `prefill_indexer` → `dsa_mqa_logits_prefill` + `dsa_topk_prefill` 两个 slot（按 logits 预算分块，每块各发射一次）；
//! - `mla_cache_append` → L1 `mla_cache_append`（在 q 吸收之前写）；
//! - `kpool_sparse_mla` → 现有复合 L2 op `Glm53KpoolSparseMlaOp`（index remap、prefill、decode 三个 slot）；
//!   在 `dsl::when` 里且谓词不成立时不调用它的 eval：三个 slot 写零，Input 照它的 `derive_shape` 在这里重写（那个函数是私有的）；
//! - `indexer_weight_scale` / `gather_pools` / `write_pools` / `seed_pool_tail` / `expand_pools` / `index_key_layer_norm`：引擎里各有专门的
//!   kernel，还没有 L1 kind，按 `elementwise` 的字节占位计价；操作数和 `math` 写明真实的计算；
//! - 其余没有专门 L1 kind 的小发射（[`launch`] 和它上面的几个函数）：逐次列出，按 `elementwise` 的字节计价，`math` 写明各算什么；
//! - `glue`：只知道读写多少字节的 layout copy，每行字节数是原 worklet 测出来的常数。
//!
//! indexer 的池 cache、尾部环和 MLA cache 是请求状态（`dsl::request_state`），读写它们的 op 都列作操作数。KV 容量另由部署的 cache 布局算，
//! 不从这里的 shape 推。

use crate::common::gpu::{compute_capability, sm_count};
use crate::unison::op::compound::glm53_kpool_sparse_mla::{Glm53KpoolSparseMlaConfig, Glm53KpoolSparseMlaInput, Glm53KpoolSparseMlaOp};
use crate::timing::bridge::DType;
use crate::timing::kernels::dsa_topk_prefill::takes_row_starts;
use crate::timing::kernels::sparse_indexer_topk::COOPERATIVE_MAX_ROWS;
use crate::timing::kernels::{
    BatchedGemmKernel, BatchedGemmKernelConfig, BatchedGemmKernelInput, DsaMqaLogitsPrefillKernel,
    DsaMqaLogitsPrefillKernelConfig, DsaMqaLogitsPrefillKernelInput, DsaPagedMqaLogitsDecodeKernel,
    DsaPagedMqaLogitsDecodeKernelConfig, DsaPagedMqaLogitsDecodeKernelInput, DsaPersistentTopkDecodeKernel,
    DsaPersistentTopkDecodeKernelConfig, DsaPersistentTopkDecodeKernelInput, DsaPooledIndexCacheUpdateKernel,
    DsaPooledIndexCacheUpdateKernelConfig, DsaPooledIndexCacheUpdateKernelInput, DsaTopkPrefillKernel,
    DsaSparseIndexRemapKernelInput, DsaSparseMlaAttentionKernelInput,
    DsaTopkPrefillKernelConfig, DsaTopkPrefillKernelInput, ElementwiseKernel, ElementwiseKernelConfig,
    ElementwiseKernelInput, GemmFp32OutputKernel, GemmFp32OutputKernelConfig, GemmFp32OutputKernelInput,
    MlaCacheAppendKernel, MlaCacheAppendKernelConfig, MlaCacheAppendKernelInput, QKvRmsNormKernel, QKvRmsNormKernelConfig, QKvRmsNormKernelInput,
};
use std::cell::OnceCell;
use std::sync::Mutex;

use crate::timing::slot_input::{DsaIndexerPrefillLog, DsaSparseMlaDecodeLog, DsaSparseMlaPrefillLog};
use crate::timing::kernels::{DsaMqaLogitsPrefillSpec, DsaSparseIndexRemapSpec, DsaSparseMlaAttentionSpec, DsaTopkPrefillSpec, MlaCacheAppendSpec, BatchedGemmSpec, DsaPagedMqaLogitsDecodeSpec, DsaPersistentTopkDecodeSpec, DsaPooledIndexCacheUpdateSpec, ElementwiseSpec, GemmFp32OutputSpec, QKvRmsNormSpec};
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, CoverageFlags, Dim, Evaluator, LeafMetrics, PerfApiBridge, Probe, SlotInput};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::math::{OpMath, PoolCompressionMath, ReductionKernel, RowGroup, SparseMlaRows, INDEX_FP8_QUANT, INDEX_KEY_LAYER_NORM_EPS};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames, SlotLaunches};
use crate::unison::op::workspace::{Workspace, WorkspaceKind, WorkspaceQuery};

/// Sim 的 DType 没有 int32：索引类输出（top-k 下标、展开后的池下标）借 Fp32 表示每个 4 字节。不计价。
const INDEX_STANDIN_DTYPE: DType = DType::Fp32;

/// prefill indexer 的 key 工作区：每个 max_model_len 40 个 key（照原 worklet `PREFILL_KEY_WORKSPACE_PER_MODEL_LEN`）。
const PREFILL_KEY_WORKSPACE_PER_MODEL_LEN: u64 = 40;

// ───────────────────────── q / kv 的 RMSNorm ─────────────────────────

/// 一次 launch 同时归一化打包张量的 "q" 段和 "kv" 段（vLLM 的 fused q/kv a norm）。输出与输入同 shape。
/// weights 是 [q 的 norm 权重, kv 的 norm 权重]；训练给 None：backward 还没有写它们的梯度。
pub fn q_kv_rms_norm(name: &str, packed: Tensor, weights: Option<[Tensor; 2]>, epsilon: f64) -> Tensor {
    let packed_info = dsl::tensor_info(packed);
    let op_description = QKvRmsNormOpDescription {
        config: QKvRmsNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            q_dim: packed_info.part_width("q").clone(),
            kv_dim: packed_info.part_width("kv").clone(),
            rms_eps_bits: epsilon.to_bits(),
            dtype: packed_info.dtype,
        },
        row_count_source: packed_info.row_count_source(),
        has_weights: weights.is_some(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: packed_info.shape.clone(), dtype: packed_info.dtype };
    let reads = [packed].into_iter().chain(weights.into_iter().flatten()).collect();
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::RmsNorm { eps: Some(epsilon) }, reads, vec![output], vec![])[0]
}

struct QKvRmsNormOpDescription {
    config: QKvRmsNormKernelConfig,
    row_count_source: RowCountSource,
    /// 只影响操作数名。
    has_weights: bool,
}

impl OpDescription for QKvRmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("q_kv_rms_norm {:?} num_tokens={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: if self.has_weights { &["input", "q_norm", "kv_norm"] } else { &["input"] }, writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<QKvRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = QKvRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltQKvRmsNormOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltQKvRmsNormOp {
    name: String,
    kernel: QKvRmsNormKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltQKvRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, QKvRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
    /// vLLM `models/common/ops/fused_qk_rmsnorm.py`: it allocates its outputs only.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (query.backend == "vllm_triton").then(Vec::new)
    }
}

// ───────────────────────── 按头的 batched gemm ─────────────────────────

/// 每个头一个 gemm：input [rows, heads·k]，weight [heads, n, k]，输出 [rows, heads·n]。
/// MLA 的 q absorb（k = qk_nope，n = latent）和 v up（k = latent，n = v_head_dim）各用自己的 backend，
/// 由部署的 `BackendDefaults` 按调用名区分（`.call("dsa.q_absorb", …)`）。
pub fn batched_gemm(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    record_batched_gemm(name, input, weight, None)
}

/// 同 [`batched_gemm`]，结果写进已有的 output（可以是一段行的视图：`dsl::view_with_rows`）。
pub fn batched_gemm_into(name: &str, input: Tensor, weight: Tensor, output: Tensor) {
    record_batched_gemm(name, input, weight, Some(output));
}

fn record_batched_gemm(name: &str, input: Tensor, weight: Tensor, existing_output: Option<Tensor>) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let weight_info = dsl::tensor_info(weight);
    let [heads, output_columns, inner_dimension] = match weight_info.shape.as_slice() {
        [heads, output_columns, inner_dimension] => [heads.fixed().clone(), output_columns.fixed().clone(), inner_dimension.fixed().clone()],
        _ => panic!("{name}: {} 应为 [heads, n, k]", weight_info.name),
    };
    assert_eq!(input_info.last_fixed_dimension().get(), heads.get() * inner_dimension.get(), "{name}: {} 的宽度应为 heads·k", input_info.name);
    assert_eq!(input_info.dtype, weight_info.dtype, "{name}: 两个操作数 dtype 不同");
    let op_description = BatchedGemmOpDescription {
        config: BatchedGemmKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_batches: heads.clone(),
            n: output_columns.clone(),
            k: inner_dimension,
            dtype: weight_info.dtype,
        },
        row_count_source: input_info.row_count_source(),
    };
    let shape = vec![input_info.shape[0].clone(), Extent::Fixed(heads * output_columns)];
    if let Some(output) = existing_output {
        dsl::expect_shape(name, output, &shape);
        dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![], vec![output]);
        return output;
    }
    let output = NewOutput { name: format!("{name}.output"), shape, dtype: input_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![input, weight], vec![output], vec![])[0]
}

struct BatchedGemmOpDescription {
    config: BatchedGemmKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for BatchedGemmOpDescription {
    fn fold_key(&self) -> String {
        format!("batched_gemm {:?} m={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input", "weight"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<BatchedGemmSpec>(call_name, config.compute_dtype())?;
        let kernel = BatchedGemmKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltBatchedGemmOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltBatchedGemmOp {
    name: String,
    kernel: BatchedGemmKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltBatchedGemmOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, BatchedGemmKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
    /// No memory beside the operands, measured on a B200 with vLLM 5629b2614 (Slurm job 33484, 512, 768 and 1024 rows): 0 bytes above
    /// the output in torch's allocator, no change outside it at the driver's 2 MiB steps.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        matches!(query.backend, "torch_mla_q_absorb_no_rope" | "torch_mla_v_up_unpadded").then(Vec::new)
    }
}

// ───────────────────────── indexer 的 head weights ─────────────────────────

/// indexer 的每头权重：vLLM 在 fp32 里算 `weights_proj(hidden.float())`。L1 是 fp32 输入的 `gemm_fp32_output`；
/// 那次 cast 是另一次发射（[`cast_to_fp32`]），这里读它的输出；训练的模型没有单列它，直接给 bf16 的 hidden。
/// weight [index_heads, hidden]，输出 [rows, index_heads] fp32。
pub fn indexer_head_weights(name: &str, hidden: Tensor, weight: Tensor) -> Tensor {
    let hidden_info = dsl::tensor_info(hidden);
    let weight_info = dsl::tensor_info(weight);
    let inner_dimension = hidden_info.last_fixed_dimension().clone();
    assert_eq!(weight_info.shape[1].fixed(), &inner_dimension, "{name}: 内维不匹配");
    let output_columns = weight_info.shape[0].clone();
    let op_description = IndexerHeadWeightsOpDescription {
        config: GemmFp32OutputKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            n: output_columns.fixed().clone(),
            k: inner_dimension,
            input_dtype: DType::Fp32,
        },
        row_count_source: hidden_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![hidden_info.shape[0].clone(), output_columns], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), vec![hidden, weight], vec![output], vec![])[0]
}

struct IndexerHeadWeightsOpDescription {
    config: GemmFp32OutputKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for IndexerHeadWeightsOpDescription {
    fn fold_key(&self) -> String {
        format!("gemm_fp32_output {:?} m={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input", "weight"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GemmFp32OutputSpec>(call_name, config.compute_dtype())?;
        let kernel = GemmFp32OutputKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltIndexerHeadWeightsOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltIndexerHeadWeightsOp {
    name: String,
    kernel: GemmFp32OutputKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltIndexerHeadWeightsOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, GemmFp32OutputKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
    /// No memory beside the operands, measured on a B200 with vLLM 5629b2614 (Slurm job 33484, 512, 768 and 1024 rows): 0 bytes above
    /// the output in torch's allocator, no change outside it at the driver's 2 MiB steps. cuBLAS
    /// itself takes 71,303,168 bytes once per process, at its first call.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (query.backend == "torch_cublas").then(Vec::new)
    }
}

// ───────────────────────── 字节占位的 glue ─────────────────────────

/// glue 按多少行发射、发射几次。没有行的迭代不发射。
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RowwiseOpRowCount {
    /// 这一迭代的全部真实 token。
    Tokens,
    /// prefill（含 chunked）请求的新 token 数。
    PrefillTokens,
    /// rows 的每行 row_bytes 字节，合成每行 priced_row_bytes 字节来计价（向上取整）。elementwise 的行按总字节存，这样用得上已测的行。
    Repacked { rows: RowCountSource, row_bytes: u32, priced_row_bytes: u32 },
    /// prefill token 数除以它，向上取整：每行字节数很小的发射，按几行合成一行计价。
    PrefillTokensDividedBy(u32),
    /// 有 prefill 的迭代里固定这么多行，和批次大小无关。
    FixedWithPrefill(u32),
    /// 全部 prefill 行，只在 prefill indexer 被跳过（全部选中，host 直接写因果下标）的迭代发射。
    CausalPrefillTokens { index_topk: u32 },
    /// prefill indexer 的每次打分各发射一次，行数是那次打分的行数。
    PrefillIndexerChunks(PrefillIndexerPlan),
    /// prefill indexer 每打一包请求发射一次，行数是这一包请求的池数。
    PrefillIndexerPacks(PrefillIndexerPlan),
    /// decode 请求的全部行（投机验证时多于请求数）。
    DecodeRows,
    /// decode 行，只在 decode indexer 跑的迭代发射（见 [`decode_indexer_runs`]）。
    IndexedDecodeRows { index_topk: u32 },
    /// decode 行，只在 decode indexer 被跳过（全部选中，host 直接写因果下标）的迭代发射。
    CausalDecodeRows { index_topk: u32 },
}

impl RowwiseOpRowCount {
    /// 每次发射的行数；不发射时为空。同样的发射重复几遍另由 [`RowwiseOpCost::launch_count`] 记。
    fn launches(self, batch: &IterationBatch) -> Vec<u32> {
        let when = |runs: bool, rows: u32| if runs { rows } else { 0 };
        let prefill_tokens = batch.prefill_token_count();
        let mut launches = match self {
            RowwiseOpRowCount::Tokens => vec![batch.resolve_row_count(RowCountSource::Tokens)],
            RowwiseOpRowCount::Repacked { rows, row_bytes, priced_row_bytes } => {
                let bytes = u64::from(batch.resolve_row_count(rows)) * u64::from(row_bytes);
                vec![u32::try_from(bytes.div_ceil(u64::from(priced_row_bytes))).expect("Repacked 的行数超出 u32")]
            }
            RowwiseOpRowCount::PrefillTokens => vec![prefill_tokens],
            RowwiseOpRowCount::PrefillTokensDividedBy(divisor) => vec![prefill_tokens.div_ceil(divisor)],
            RowwiseOpRowCount::FixedWithPrefill(rows) => vec![when(prefill_tokens > 0, rows)],
            RowwiseOpRowCount::CausalPrefillTokens { index_topk } => vec![when(prefill_indexer_rows(batch, index_topk) == 0, prefill_tokens)],
            RowwiseOpRowCount::PrefillIndexerChunks(plan) => indexer_chunks(batch, &plan).iter().map(|chunk| chunk.query_count).collect(),
            RowwiseOpRowCount::PrefillIndexerPacks(plan) => indexer_chunks(batch, &plan).iter().map(|chunk| chunk.gathered_pools).collect(),
            RowwiseOpRowCount::DecodeRows => vec![batch.decode_row_count()],
            RowwiseOpRowCount::IndexedDecodeRows { index_topk } => vec![when(decode_indexer_runs(batch, index_topk), batch.decode_row_count())],
            RowwiseOpRowCount::CausalDecodeRows { index_topk } => vec![when(!decode_indexer_runs(batch, index_topk), batch.decode_row_count())],
        };
        launches.retain(|&rows| rows > 0);
        launches
    }
}

/// 一个 glue 的计价：每行读写多少字节（原 worklet 测出的常数）、按什么行发射、发射几次。
#[derive(Clone, Copy, Debug)]
pub struct RowwiseOpCost {
    pub input_bytes_per_row: u32,
    pub output_bytes_per_row: u32,
    pub rows: RowwiseOpRowCount,
    /// 同样的 launch 发几次：编成 `Scale{launch_count}`。
    pub launch_count: u32,
    /// 部署的 kernel path 不发射它时为假：slot 照样在，写零（照原 worklet 的 push_or_zero）。
    pub kernel_runs: bool,
}

/// 字节占位的 glue，产生一个新张量 [reads[0] 的行, output_width]。行数为零的迭代写零。
pub fn glue(name: &str, reads: &[Tensor], output_width: Dim, output_dtype: DType, cost: RowwiseOpCost) -> Tensor {
    let op_description = glue_op_description(cost, OperandNames::default());
    let output = NewOutput { name: format!("{name}.output"), shape: vec![reads[0].shape()[0].clone(), Extent::Fixed(output_width)], dtype: output_dtype };
    dsl::record_op(name, Box::new(op_description), reads.to_vec(), vec![output], vec![])[0]
}

/// indexer key 的 LayerNorm（weight 和 bias 都是 [index_dim] fp32），按 cost 的字节计价。
pub fn index_key_layer_norm(name: &str, key: Tensor, [weight, bias]: [Tensor; 2], cost: RowwiseOpCost) -> Tensor {
    let output = NewOutput { name: format!("{name}.output"), shape: key.shape(), dtype: key.dtype() };
    let math = OpMath::LayerNorm { eps: INDEX_KEY_LAYER_NORM_EPS, reduction: ReductionKernel::Persistent };
    let names = OperandNames { reads: &["key", "weight", "bias"], writes: &["output"] };
    dsl::record_op_with_math(name, Box::new(glue_op_description(cost, names)), math, vec![key, weight, bias], vec![output], vec![])[0]
}

/// 每头权重乘上 query 的量化 scale 和 softmax scale（index_head_dim^-0.5 · index_heads^-0.5），按 cost 的字节计价。
/// head_weights、query_scale 和输出都是 [rows, index_heads] fp32。
pub fn indexer_weight_scale(name: &str, head_weights: Tensor, query_scale: Tensor, indexer: &KpoolIndexer, cost: RowwiseOpCost) -> Tensor {
    dsl::expect_shape(name, query_scale, &head_weights.shape());
    let math = OpMath::IndexerWeightScale { scale: indexer.softmax_scale() };
    let names = OperandNames { reads: &["head_weights", "query_scale"], writes: &["output"] };
    let output = NewOutput { name: format!("{name}.output"), shape: head_weights.shape(), dtype: head_weights.dtype() };
    dsl::record_op_with_math(name, Box::new(glue_op_description(cost, names)), math, vec![head_weights, query_scale], vec![output], vec![])[0]
}

/// 没有专门 L1 kind 的一次发射，按 cost 的字节计价。math 写明算什么。outputs 是新张量，in_place 是原地写的（也要列在 reads 里，除非
/// 这次发射把它整个写满）；names 和 reads / outputs‖in_place 逐位对应。返回新张量。
pub fn launch(name: &str, math: OpMath, names: OperandNames, reads: &[Tensor], outputs: Vec<NewOutput>, in_place: &[Tensor], cost: RowwiseOpCost) -> Vec<Tensor> {
    dsl::record_op_with_math(name, Box::new(glue_op_description(cost, names)), math, reads.to_vec(), outputs, in_place.to_vec())
}

/// 只给别的发射准备下标、掩码、长度的小发射：没有 IR 张量，formula 写明算什么。行数为零的迭代写零。
///
/// 读写不接成 IR 张量：读的是批次的元数据（每行的位置、每请求的长度），IR 用批次描述它们，不当张量传；接上输出就要给读它的
/// kernel 加操作数。所以清单里没有它们的输出（每行 4 字节的 int32），workspace 也保持未知。
pub fn helper_launch(name: &str, formula: &'static str, cost: RowwiseOpCost) {
    launch(name, OpMath::Launch { formula }, OperandNames::default(), &[], vec![], &[], cost);
}

fn glue_op_description(cost: RowwiseOpCost, operand_names: OperandNames) -> GlueOpDescription {
    GlueOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: cost.input_bytes_per_row.into(),
            output_bytes_per_token: cost.output_bytes_per_row.into(),
        },
        cost,
        operand_names,
    }
}

struct GlueOpDescription {
    config: ElementwiseKernelConfig,
    cost: RowwiseOpCost,
    operand_names: OperandNames,
}

impl OpDescription for GlueOpDescription {
    fn approximation(&self) -> Option<dsl::Approximation> {
        Some(dsl::ONLY_BYTES_KNOWN)
    }
    fn fold_key(&self) -> String {
        format!("elementwise {:?} {:?}", self.config, self.cost)
    }
    fn operand_names(&self) -> OperandNames {
        self.operand_names
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ElementwiseSpec>(call_name, config.compute_dtype())?;
        let kernel = ElementwiseKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGlueOp { name, kernel, cost: self.cost }))
    }
}

struct BuiltGlueOp {
    name: String,
    kernel: ElementwiseKernel,
    cost: RowwiseOpCost,
}

impl BuiltOp for BuiltGlueOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let leaf = builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config());
        if self.cost.launch_count == 1 {
            leaf
        } else {
            CostNode::Scale { n: self.cost.launch_count, child: Box::new(leaf) }
        }
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let launches = self.cost.rows.launches(batch);
        let mut metrics = LeafMetrics::ZERO;
        if active && self.cost.kernel_runs {
            for &num_tokens in &launches {
                metrics.add_fanin(self.kernel.eval(&ElementwiseKernelInput { num_tokens }));
            }
        }
        evaluator.push(metrics, || ElementwiseKernelInput { num_tokens: launches.iter().sum() }.into());
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        self.cost.kernel_runs && !self.cost.rows.launches(batch).is_empty()
    }
    fn forwards_input(&self) -> bool {
        !self.cost.kernel_runs
    }
    fn slot_launches(&self, batch: &IterationBatch, _slot: usize) -> Option<SlotLaunches> {
        let inputs = self.cost.rows.launches(batch).into_iter().map(|num_tokens| ElementwiseKernelInput { num_tokens }.into()).collect();
        Some(SlotLaunches { inputs, repeat: self.cost.launch_count, restricted_backends: Vec::new() })
    }
}

// ───────────────────────── kpool indexer ─────────────────────────

/// kpool indexer 的形状和物理约定：indexer 头在 TP rank 间复制（不切）。
#[derive(Clone, Debug)]
pub struct KpoolIndexer {
    pub index_heads: Dim,
    pub index_head_dim: Dim,
    pub index_topk: u32,
    /// 每 tokens_per_pool 个 token 汇成一个池（模型 config 的 index_kpool）；top-k 在池上选（index_topk / tokens_per_pool 个池）。
    pub tokens_per_pool: u32,
    pub max_model_len: u32,
    pub cache_block_size: u32,
    /// prefill logits 一块最多多少字节（部署的 kernel path 设定）。
    pub max_logits_bytes: u64,
    /// 每个 decode 请求这一迭代的行数：普通解码 1，投机验证 1 + draft 数。部署定，进 kernel config。
    pub verify_width: u32,
    /// 上下文长短不一的 decode 批次怎么计价。
    pub decode_pricing: DecodeIndexerPricing,
    /// 有 prefill 就打分，不看批次里的上下文长度：在 ShardQ 的那份批次上用，它的上下文是折算过的，要不要打分已由整批决定。
    pub scores_every_prefill: bool,
}

/// 上下文长短不一的 decode 批次，indexer 的 logits 和 top-k 怎么计价。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeIndexerPricing {
    /// 两个 kernel 都按最长的上下文，top-k 用均匀随机分数的网格。
    LongestContext,
    /// 按每个 kernel 怎么分摊不等长的请求计价：logits 按平均池数；top-k 一行一个 CTA，一波放得下时按最长的行，
    /// 放不下时把各行依次派给最早空出来的 SM。
    /// cooperative：引擎对不超过 64 行的批次改用 cooperative top-k（给出它的候选 backend），
    /// 只在长行 kernel 是引擎 auto 链上的那几个、且 GPU 支持时生效。
    PerRequest { cooperative: Option<&'static [&'static str]> },
}

/// prefill indexer 怎么分块（vLLM 的 `_split_indexer_prefill_chunks`）要用的量。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PrefillIndexerPlan {
    index_topk: u32,
    tokens_per_pool: u32,
    max_model_len: u32,
    max_logits_bytes: u64,
    scores_every_prefill: bool,
}

impl KpoolIndexer {
    pub fn prefill_plan(&self) -> PrefillIndexerPlan {
        PrefillIndexerPlan { index_topk: self.index_topk, tokens_per_pool: self.tokens_per_pool, max_model_len: self.max_model_len, max_logits_bytes: self.max_logits_bytes,
            scores_every_prefill: self.scores_every_prefill }
    }

    /// 选出的池展开之后一行多少个下标：index_topk 个，加上还没满的池里最多 tokens_per_pool − 1 个。
    pub fn expanded_width(&self) -> u32 {
        self.index_topk + self.tokens_per_pool - 1
    }

    pub(super) fn selected_pool_count(&self) -> u32 {
        self.index_topk / self.tokens_per_pool
    }

    /// 出处（vLLM 5629b2614）：`models/glm5next/common/attention.py` 的 `self.softmax_scale`。
    pub(super) fn softmax_scale(&self) -> f64 {
        f64::from(self.index_head_dim.get()).powf(-0.5) * f64::from(self.index_heads.get()).powf(-0.5)
    }

    pub(super) fn pool_compression(&self) -> PoolCompressionMath {
        PoolCompressionMath { tokens_per_pool: self.tokens_per_pool, pools_per_page: self.cache_block_size, quant: INDEX_FP8_QUANT }
    }
}

/// indexer 每个请求的状态，和压缩一池时用的参数。
#[derive(Clone, Copy)]
pub struct IndexPools {
    /// [Requests, max_model_len / tokens_per_pool, index_dim + 4] fp8：每池一个旋转并量化后的 key（"key" 段）和它的 scale
    /// （"scale" 段，4 个相同的 UE8M0 字节，借 fp8 表示）。
    pub pool_cache: Tensor,
    /// [Requests, 2, ring, index_dim] bf16：最近 ring 个 token 的 key（0）和 gate_score（1），token 位置 p 在 p % ring。
    pub tail_cache: Tensor,
    /// [tokens_per_pool, index_dim] fp32 参数：加在 gate_score 上。
    pub position_bias: Tensor,
}

impl IndexPools {
    /// prefix 是层内的名字前缀，例如 `layers.3.dsa.indexer`。
    pub fn new(prefix: &str, indexer: &KpoolIndexer) -> Self {
        let (tokens_per_pool, index_dim) = (Dim::param("index_kpool", indexer.tokens_per_pool), indexer.index_head_dim.clone());
        let pools = Dim::param("max_model_len", indexer.max_model_len) / tokens_per_pool.clone();
        let state = |name: &str, shape: Vec<Dim>, dtype: DType| {
            let shape = std::iter::once(Extent::BatchRows(RowCountSource::Requests)).chain(shape.into_iter().map(Extent::Fixed)).collect();
            dsl::request_state(&format!("{prefix}.{name}"), shape, dtype)
        };
        let pool_cache = state("pool_cache", vec![pools, index_dim.clone() + Dim::lit(4)], DType::Fp8E4m3);
        dsl::define_parts(pool_cache, &[("key", index_dim.clone()), ("scale", Dim::lit(4))]);
        IndexPools {
            pool_cache,
            tail_cache: state("tail_cache", vec![Dim::lit(2), tokens_per_pool.clone(), index_dim.clone()], DType::Bf16),
            position_bias: dsl::parameter_converted_from(&format!("{prefix}.kpool_position_bias"), vec![tokens_per_pool, index_dim], DType::Fp32, Some(DType::Bf16)),
        }
    }
}

/// 每个 prefill token 取出以它结尾的一池 (key, gate_score)，各 [PrefillTokens, tokens_per_pool, index_dim]；按 cost 的字节计价。
pub fn gather_pools(name: &str, index_key: Tensor, gate_score: Tensor, indexer: &KpoolIndexer, cost: RowwiseOpCost) -> (Tensor, Tensor) {
    let pools = |suffix: &str| NewOutput {
        name: format!("{name}.{suffix}"),
        shape: vec![Extent::BatchRows(RowCountSource::PrefillTokens), Extent::Fixed(Dim::param("index_kpool", indexer.tokens_per_pool)), Extent::Fixed(indexer.index_head_dim.clone())],
        dtype: index_key.dtype(),
    };
    let names = OperandNames { reads: &["key", "gate_score"], writes: &["key_pools", "gate_score_pools"] };
    let math = OpMath::GatherPools { tokens_per_pool: indexer.tokens_per_pool };
    let outputs = dsl::record_op_with_math(name, Box::new(glue_op_description(cost, names)), math, vec![index_key, gate_score],
        vec![pools("key_pools"), pools("gate_score_pools")], vec![]);
    (outputs[0], outputs[1])
}

/// 把 prefill 里凑满的池各压成一个 key，原地写进 pool_cache；按 cost 的字节计价。
pub fn write_pools(name: &str, (key_pools, gate_score_pools): (Tensor, Tensor), pools: &IndexPools, indexer: &KpoolIndexer, cost: RowwiseOpCost) {
    let names = OperandNames { reads: &["key_pools", "gate_score_pools", "position_bias", "pool_cache"], writes: &["pool_cache"] };
    dsl::record_op_with_math(name, Box::new(glue_op_description(cost, names)), OpMath::WritePools(indexer.pool_compression()),
        vec![key_pools, gate_score_pools, pools.position_bias, pools.pool_cache], vec![], vec![pools.pool_cache]);
}

/// 把每个 prefill 请求最后几个 token 的 key 和 gate_score 原地写进 tail_cache；按 cost 的字节计价。
pub fn seed_pool_tail(name: &str, index_key: Tensor, gate_score: Tensor, pools: &IndexPools, indexer: &KpoolIndexer, cost: RowwiseOpCost) {
    let names = OperandNames { reads: &["key", "gate_score", "tail_cache"], writes: &["tail_cache"] };
    dsl::record_op_with_math(name, Box::new(glue_op_description(cost, names)), OpMath::SeedPoolTail { tokens_per_pool: indexer.tokens_per_pool },
        vec![index_key, gate_score, pools.tail_cache], vec![], vec![pools.tail_cache]);
}

/// 选中的池展开成 token 下标 [pools 的行数, index_topk + tokens_per_pool − 1]（int32，借 fp32 表示）；按 cost 的字节计价。
/// decode 行和 prefill 行各发射一次（先 prefill），rows 说明这次是哪些行，输出里只有这些行有内容。
pub fn expand_pools(name: &str, pools: Tensor, rows: RowGroup, indexer: &KpoolIndexer, cost: RowwiseOpCost) -> Tensor {
    let names = OperandNames { reads: &["pools"], writes: &["output"] };
    let math = OpMath::ExpandPools { tokens_per_pool: indexer.tokens_per_pool, rows };
    launch(name, math, names, &[pools], vec![index_output(name, pools, indexer.expanded_width())], &[], cost)[0]
}

/// 选中的池号转成 int64，给 [`expand_pools`] 读。Sim 的 DType 没有整数，借 fp32 表示：输出的一个 int64 占两列。
pub fn pool_ids_to_int64(name: &str, pools: Tensor, rows: RowGroup, indexer: &KpoolIndexer, cost: RowwiseOpCost) -> Tensor {
    let names = OperandNames { reads: &["input"], writes: &["output"] };
    launch(name, OpMath::ToInt64 { rows }, names, &[pools], vec![index_output(name, pools, 2 * indexer.selected_pool_count())], &[], cost)[0]
}

/// 和 rows_like 行数相同的下标张量。
fn index_output(name: &str, rows_like: Tensor, width: u32) -> NewOutput {
    NewOutput { name: format!("{name}.output"), shape: vec![rows_like.shape()[0].clone(), Extent::Fixed(Dim::lit(width))], dtype: INDEX_STANDIN_DTYPE }
}

/// 稀疏 attention 读的下标缓冲 [Tokens, width]（int32，借 fp32 表示）：请求内的 token 位置，−1 是空位。
/// 先由 [`clear_token_indices`] 填满 −1，再由 [`write_token_indices`] 或 [`write_causal_indices`] 写进各行。
pub fn token_indices(name: &str, width: u32) -> Tensor {
    dsl::uninitialized_activation(name, vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(width))], INDEX_STANDIN_DTYPE, false)
}

pub fn clear_token_indices(name: &str, buffer: Tensor, cost: RowwiseOpCost) {
    launch(name, OpMath::ClearTokenIndices { value: -1 }, OperandNames { reads: &[], writes: &["token_indices"] }, &[], vec![], &[buffer], cost);
}

/// 展开的下标拷进缓冲这些行的前几列。
pub fn write_token_indices(name: &str, expanded: Tensor, buffer: Tensor, rows: RowGroup, cost: RowwiseOpCost) {
    let names = OperandNames { reads: &["indices", "token_indices"], writes: &["token_indices"] };
    launch(name, OpMath::WriteTokenIndices { rows }, names, &[expanded, buffer], vec![], &[buffer], cost);
}

/// 不打分：这些行看自己和之前的全部 token。
pub fn write_causal_indices(name: &str, buffer: Tensor, rows: RowGroup, cost: RowwiseOpCost) {
    let names = OperandNames { reads: &["token_indices"], writes: &["token_indices"] };
    launch(name, OpMath::WriteCausalIndices { rows }, names, &[buffer], vec![], &[buffer], cost);
}

/// 打分之前把 prefill 请求散在各页的池 key 和 scale 拷成连续的一份（形状同 pool_cache，每个请求只有前几个池有内容）；按 cost 的字节计价。
pub fn gather_pool_keys(name: &str, pools: &IndexPools, indexer: &KpoolIndexer, cost: RowwiseOpCost) -> Tensor {
    let names = OperandNames { reads: &["pool_cache"], writes: &["pool_keys"] };
    // pool_cache 的请求数是声明它的那份批次的；拷出来的只有当前批次的请求。
    let mut shape = pools.pool_cache.shape();
    shape[0] = Extent::BatchRows(shape[0].row_count_source());
    let output = NewOutput { name: format!("{name}.pool_keys"), shape, dtype: pools.pool_cache.dtype() };
    launch(name, OpMath::GatherPoolKeys { tokens_per_pool: indexer.tokens_per_pool }, names, &[pools.pool_cache], vec![output], &[], cost)[0]
}

/// hidden 转成 fp32（indexer 的 head_weights 读它）；按 cost 的字节计价。
pub fn cast_to_fp32(name: &str, input: Tensor, cost: RowwiseOpCost) -> Tensor {
    let output = NewOutput { name: format!("{name}.output"), shape: input.shape(), dtype: DType::Fp32 };
    launch(name, OpMath::ToFp32, OperandNames { reads: &["input"], writes: &["output"] }, &[input], vec![output], &[], cost)[0]
}

/// 把每个 decode 请求这一步的 key 写进请求的尾部环，凑满一池就压缩进 fp8 的 indexer cache；两个 cache 都原地写。
/// 每请求 `verify_width` 个 token；尾部环按正好一池长计价。没有 decode 时写零。
pub fn pooled_index_cache_update(name: &str, index_key: Tensor, gate_score: Tensor, pools: &IndexPools, indexer: &KpoolIndexer) {
    let key_info = dsl::tensor_info(index_key);
    assert_eq!(key_info.last_fixed_dimension(), &indexer.index_head_dim, "{name}: {} 的宽度应为 index_head_dim", key_info.name);
    let op_description = PooledIndexCacheUpdateOpDescription {
        config: DsaPooledIndexCacheUpdateKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            next_n: indexer.verify_width,
            pool_size: indexer.tokens_per_pool,
            tail_ring: indexer.tokens_per_pool,
            index_dim: indexer.index_head_dim.clone(),
            block_size: indexer.cache_block_size,
            input_dtype: key_info.dtype,
            cache_dtype: DType::Fp8E4m3,
        },
    };
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::UpdatePools(indexer.pool_compression()),
        vec![index_key, gate_score, pools.position_bias, pools.tail_cache, pools.pool_cache], vec![], vec![pools.tail_cache, pools.pool_cache]);
}

struct PooledIndexCacheUpdateOpDescription {
    config: DsaPooledIndexCacheUpdateKernelConfig,
}

impl OpDescription for PooledIndexCacheUpdateOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_pooled_index_cache_update {:?}", self.config)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["key", "gate_score", "position_bias", "tail_cache", "pool_cache"], writes: &["tail_cache", "pool_cache"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaPooledIndexCacheUpdateSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaPooledIndexCacheUpdateKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPooledIndexCacheUpdateOp { name, kernel }))
    }
}

struct BuiltPooledIndexCacheUpdateOp {
    name: String,
    kernel: DsaPooledIndexCacheUpdateKernel,
}

impl BuiltOp for BuiltPooledIndexCacheUpdateOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_requests = batch.decode_request_count();
        eval_atomic_op(&self.kernel, DsaPooledIndexCacheUpdateKernelInput { num_requests }, active && num_requests > 0, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        batch.decode_request_count() > 0
    }
    /// vLLM `models/glm5next/nvidia/ops/kpool_compress.py`, `kpool_decode_update_and_maybe_write_cache_batched`: in place.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (query.backend == "vllm_fork_triton").then(Vec::new)
    }
}

/// decode 请求的池 logits：每个 decode 请求一行，对最长的上下文的池数计价。没有 decode 时写零。
/// query 是 fp8 量化后的 indexer query，weights 是每头的 fp32 权重，池的 key 从 pool_cache 读。输出 logits [Tokens, max_model_len / tokens_per_pool]。
pub fn paged_mqa_logits_decode(name: &str, query: Tensor, weights: Tensor, pool_cache: Tensor, indexer: &KpoolIndexer) -> Tensor {
    let max_model_len = Dim::param("max_model_len", indexer.max_model_len);
    let op_description = PagedMqaLogitsDecodeOpDescription {
        config: DsaPagedMqaLogitsDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            next_n: indexer.verify_width,
            max_model_len: max_model_len.clone(),
            num_heads: indexer.index_heads.clone(),
            head_dim: indexer.index_head_dim.clone(),
            block_size: indexer.cache_block_size,
            q_dtype: dsl::tensor_info(query).dtype,
            cache_dtype: DType::Fp8E4m3,
            scale_dtype: DType::Fp32,
            weight_dtype: dsl::tensor_info(weights).dtype,
            output_dtype: DType::Fp32,
            context_mode: "uniform".into(),
            page_mapping: "unique_scattered".into(),
            cache_format: "page_planar_fp8_fp32_scale".into(),
            clean_logits: false,
        },
        tokens_per_pool: indexer.tokens_per_pool,
        index_topk: indexer.index_topk,
        pricing: indexer.decode_pricing,
    };
    // 一列是一个池；config 里的 max_model_len 是 L1 profile 的键，照测量时的写法留着。
    let pools = max_model_len / Dim::param("index_kpool", indexer.tokens_per_pool);
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(pools)], dtype: DType::Fp32 };
    let math = OpMath::PoolLogits { tokens_per_pool: indexer.tokens_per_pool };
    dsl::record_op_with_math(name, Box::new(op_description), math, vec![query, weights, pool_cache], vec![output], vec![])[0]
}

/// decode 的 logits 和 top-k 这一迭代要不要跑：整个批次（含 prefill 请求）没有请求超过 index_topk 个 token 时全部选中，
/// host 直接写下标；这个分支在 host 上，重放整张 CUDA graph 时仍然跑捕获的长路径。
fn decode_indexer_runs(batch: &IterationBatch, index_topk: u32) -> bool {
    batch.longest_decode_context()
        .is_some_and(|longest| batch.replays_full_graph || longest > index_topk || prefill_indexer_rows(batch, index_topk) > 0)
}

/// 一个 decode 请求打分的池数：只算凑满的（vLLM 的 indexer metadata 是 `seq_lens //= compress_ratio`），至少 1，好让 kernel 有形状。
pub(super) fn decode_pool_count(context: u32, tokens_per_pool: u32) -> u32 {
    (context / tokens_per_pool).max(u32::from(context > 0))
}

/// 每个请求的池数之和除以请求数，向上取整：总池数相同的等长批次。
fn mean_decode_pools(batch: &IterationBatch, tokens_per_pool: u32) -> u32 {
    let total: u64 = batch.decode_requests.iter().map(|request| u64::from(decode_pool_count(request.kv_len, tokens_per_pool))).sum();
    total.div_ceil(u64::from(batch.decode_request_count().max(1))) as u32
}

/// decode 的 kernel 按 (decode 请求数, 最长上下文的池数) 计价。
fn decode_shape(batch: &IterationBatch, tokens_per_pool: u32) -> (u32, u32) {
    let longest = batch.longest_decode_context().unwrap_or(0);
    (batch.decode_request_count(), decode_pool_count(longest, tokens_per_pool))
}

struct PagedMqaLogitsDecodeOpDescription {
    config: DsaPagedMqaLogitsDecodeKernelConfig,
    tokens_per_pool: u32,
    index_topk: u32,
    pricing: DecodeIndexerPricing,
}

impl OpDescription for PagedMqaLogitsDecodeOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_paged_mqa_logits_decode {:?} kpool={} topk={} {:?}", self.config, self.tokens_per_pool, self.index_topk, self.pricing)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["query", "weights", "pool_cache"], writes: &["logits"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaPagedMqaLogitsDecodeSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaPagedMqaLogitsDecodeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPagedMqaLogitsDecodeOp { name, kernel, max_model_len: self.config.max_model_len.get(), tokens_per_pool: self.tokens_per_pool, index_topk: self.index_topk, pricing: self.pricing }))
    }
}

struct BuiltPagedMqaLogitsDecodeOp {
    name: String,
    kernel: DsaPagedMqaLogitsDecodeKernel,
    tokens_per_pool: u32,
    max_model_len: u32,
    index_topk: u32,
    pricing: DecodeIndexerPricing,
}

impl BuiltOp for BuiltPagedMqaLogitsDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let (batch_size, longest_pools) = decode_shape(batch, self.tokens_per_pool);
        let context_len = match self.pricing {
            DecodeIndexerPricing::LongestContext => longest_pools,
            DecodeIndexerPricing::PerRequest { .. } => mean_decode_pools(batch, self.tokens_per_pool),
        };
        eval_atomic_op(&self.kernel, DsaPagedMqaLogitsDecodeKernelInput { batch_size, context_len }, active && decode_indexer_runs(batch, self.index_topk), evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        decode_indexer_runs(batch, self.index_topk)
    }
    /// vLLM `utils/deep_gemm.py`: the all-ones query scales, one fp32 per row and head, kept per device. DeepGEMM itself allocates
    /// nothing else: its library (`third_party/deep_gemm/_C_extension.abi3.so`) names no CUDA allocation call, and torch's allocator
    /// showed 0 bytes above the output (Slurm job 33484: 512, 768 and 1024 rows, vLLM 5629b2614).
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        let config = &self.kernel.config;
        let rows = u64::from(query.batch.decode_request_count() * config.next_n);
        (query.backend == "deepgemm_fp8").then(|| vec![
            Workspace::shared("unit_mx_scales", rows * u64::from(config.num_heads.get()) * 4, WorkspaceKind::Persistent),
            block_table_workspace(query.batch, self.max_model_len, self.tokens_per_pool, config.block_size),
        ])
    }
}

/// decode 请求的池 top-k（index_topk / tokens_per_pool 个池），怎么计价见 [`DecodeIndexerPricing`]。没有 decode 时写零。输出池下标。
pub fn persistent_topk_decode(name: &str, logits: Tensor, indexer: &KpoolIndexer) -> Tensor {
    let max_model_len = Dim::param("max_model_len", indexer.max_model_len);
    let op_description = PersistentTopkDecodeOpDescription {
        config: DsaPersistentTopkDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            next_n: indexer.verify_width,
            max_model_len: max_model_len.clone(),
            top_k: indexer.selected_pool_count(),
            logits_row_stride: max_model_len,
            logits_dtype: dsl::tensor_info(logits).dtype,
            index_dtype: "int32".into(),
            context_mode: match indexer.decode_pricing {
                DecodeIndexerPricing::LongestContext => "uniform",
                DecodeIndexerPricing::PerRequest { .. } => "uniform_measured",
            }.into(),
        },
        tokens_per_pool: indexer.tokens_per_pool,
        index_topk: indexer.index_topk,
        pricing: indexer.decode_pricing,
    };
    let output = NewOutput {
        name: format!("{name}.output"),
        shape: vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(indexer.selected_pool_count()))],
        dtype: INDEX_STANDIN_DTYPE,
    };
    let math = OpMath::SelectPools { count: indexer.selected_pool_count() };
    dsl::record_op_with_math(name, Box::new(op_description), math, vec![logits], vec![output], vec![])[0]
}

struct PersistentTopkDecodeOpDescription {
    config: DsaPersistentTopkDecodeKernelConfig,
    tokens_per_pool: u32,
    index_topk: u32,
    pricing: DecodeIndexerPricing,
}

impl OpDescription for PersistentTopkDecodeOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_persistent_topk_decode {:?} kpool={} topk={} {:?}", self.config, self.tokens_per_pool, self.index_topk, self.pricing)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["logits"], writes: &["indices"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaPersistentTopkDecodeSpec>(call_name, config.compute_dtype())?;
        let kernel = DsaPersistentTopkDecodeKernel::build(name.clone(), config, bridge)?;
        let (parallel_rows, cooperative_backends) = match self.pricing {
            DecodeIndexerPricing::LongestContext => (None, None),
            DecodeIndexerPricing::PerRequest { cooperative } => (sm_count(&kernel.config.gpu_name), cooperative),
        };
        // 引擎的 auto 链：不超过 64 行用 cooperative，再长用长行 kernel。按覆盖之后的 backend 判断；SM90 以前和 SM12x 不走它。
        let gpu_supports = compute_capability(&kernel.config.gpu_name).is_some_and(|(major, _)| major >= 9 && major != 12);
        let on_auto_chain = kernel.config.backends.iter().all(|backend| LONG_ROW_BACKENDS.contains(backend));
        let cooperative_kernel = cooperative_backends.filter(|_| gpu_supports && on_auto_chain)
            .map(|backends| {
                let config = DsaPersistentTopkDecodeKernelConfig { backends: backends.to_vec(), ..self.config.clone() };
                DsaPersistentTopkDecodeKernel::build(format!("{name}.cooperative"), config, bridge)
            })
            .transpose()?;
        Ok(Box::new(BuiltPersistentTopkDecodeOp {
            name,
            kernel,
            cooperative_kernel,
            parallel_rows,
            row_time_ms: Mutex::new(Vec::new()),
            tokens_per_pool: self.tokens_per_pool,
            index_topk: self.index_topk,
        }))
    }
}

struct BuiltPersistentTopkDecodeOp {
    name: String,
    kernel: DsaPersistentTopkDecodeKernel,
    /// 不超过 `COOPERATIVE_MAX_ROWS` 行时用它；它的时间写在同一个 slot 里。
    cooperative_kernel: Option<DsaPersistentTopkDecodeKernel>,
    /// 同时跑多少行（GPU 的 SM 数）；None：整个批次按一波计价。
    parallel_rows: Option<u32>,
    /// 每行时间的缓存，按池数下标（NaN 表示还没算）。只是 kernel 和池数的函数；只存落在测量网格内的，网格外的每次重查才能每次标出来。
    /// 用 `Mutex` 只因为建好的模型要 `Sync`。
    row_time_ms: Mutex<Vec<f64>>,
    tokens_per_pool: u32,
    index_topk: u32,
}

impl BuiltPersistentTopkDecodeOp {
    /// 行数超过一波（parallel_rows）时：一次发射的固定时间 + 各行依次派给最早空出来的 SM 的完工时间。
    fn many_waves(&self, batch: &IterationBatch, parallel_rows: u32) -> LeafMetrics {
        let verify_width = self.kernel.config.next_n;
        let input = |batch_size, context_len| DsaPersistentTopkDecodeKernelInput { batch_size, context_len };
        // 每行的时间从装满 TOPK_WAVE_ROWS 行的一波里取。
        let wave_requests = (TOPK_WAVE_ROWS / verify_width).max(1);
        let fixed = self.kernel.eval(&input(wave_requests, self.index_topk / self.tokens_per_pool));
        let fixed_ms = f64::from(fixed.m.time_ms);
        let mut cache = self.row_time_ms.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let row_ms = |pools: u32| {
            let index = pools as usize;
            if let Some(&cached) = cache.get(index).filter(|cached| !cached.is_nan()) {
                return cached;
            }
            let one_wave = self.kernel.eval(&input(wave_requests, pools));
            let row_ms = (f64::from(one_wave.m.time_ms) - fixed_ms).max(0.0);
            if one_wave.coverage == CoverageFlags::EMPTY && fixed.coverage == CoverageFlags::EMPTY {
                if cache.len() <= index {
                    cache.resize(index + 1, f64::NAN);
                }
                cache[index] = row_ms;
            }
            row_ms
        };
        let pools = batch.decode_requests.iter().map(|request| decode_pool_count(request.kv_len, self.tokens_per_pool));
        let time_ms = fixed_ms + list_schedule_ms(pools, verify_width, parallel_rows, row_ms);
        // flops 和 bytes 按总池数；能量随时间缩放。
        let mut metrics = self.kernel.eval(&input(batch.decode_request_count(), mean_decode_pools(batch, self.tokens_per_pool)));
        let scale = time_ms as f32 / metrics.m.time_ms;
        metrics.m.time_ms = time_ms as f32;
        if scale.is_finite() {
            metrics.m.energy_j *= scale;
        }
        metrics
    }
}

impl BuiltOp for BuiltPersistentTopkDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let (batch_size, context_len) = decode_shape(batch, self.tokens_per_pool);
        let longest = DsaPersistentTopkDecodeKernelInput { batch_size, context_len };
        // config 的 next_n 是每请求的行数，发射的行数按它算。
        let rows = batch_size * self.kernel.config.next_n;
        let metrics = if !active || !decode_indexer_runs(batch, self.index_topk) {
            LeafMetrics::ZERO
        } else if let Some(cooperative_kernel) = self.cooperative_kernel.as_ref().filter(|_| rows <= COOPERATIVE_MAX_ROWS) {
            // 选中的 backend 不在这个 slot 的候选列表里。
            LeafMetrics { backend_index: LeafMetrics::NO_BACKEND, ..cooperative_kernel.eval(&longest) }
        } else {
            match self.parallel_rows {
                Some(parallel_rows) if rows > parallel_rows => self.many_waves(batch, parallel_rows),
                _ => self.kernel.eval(&longest),
            }
        };
        evaluator.push(metrics, || longest.into());
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        decode_indexer_runs(batch, self.index_topk)
    }
    /// vLLM `model_executor/layers/indexer_topk.py`, `RADIX_TOPK_WORKSPACE_SIZE`, in the scratch the worker shares.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (query.backend == "vllm_cuda").then(|| vec![Workspace::shared("vllm_scratch", 1 << 20, WorkspaceKind::FixedAddress)])
    }
}

/// prefill 的 indexer：只有某个 prefill 请求的上下文超过 index_topk 时才跑。按 logits 预算把 prefill 的行切块，
/// 每块发射一次 logits 和一次 top-k，各自加到一个 slot 里（`{name}.mqa_logits_prefill`、`{name}.topk_prefill`）。
/// 一块打包多个请求时 top-k 只能用接受 row starts 的 backend。输出池下标。
pub fn prefill_indexer(name: &str, query: Tensor, weights: Tensor, pool_keys: Tensor, indexer: &KpoolIndexer) -> Tensor {
    let op_description = PrefillIndexerOpDescription {
        logits: DsaMqaLogitsPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_sequences: 1,
            num_heads: indexer.index_heads.clone(),
            head_dim: indexer.index_head_dim.clone(),
            q_dtype: dsl::tensor_info(query).dtype,
            k_dtype: DType::Fp8E4m3,
            k_scale_dtype: DType::Fp32,
            weight_dtype: dsl::tensor_info(weights).dtype,
            output_dtype: DType::Fp32,
            span_mode: "single_causal_tail".into(),
            clean_logits: false,
            queries_per_key: Some(indexer.tokens_per_pool),
        },
        topk: DsaTopkPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_sequences: 1,
            top_k: indexer.selected_pool_count(),
            logits_dtype: DType::Fp32,
            index_dtype: "int32".into(),
            span_mode: "single_causal_tail".into(),
            queries_per_key: Some(indexer.tokens_per_pool),
        },
        indexer: indexer.clone(),
    };
    let output = NewOutput {
        name: format!("{name}.prefill_topk"),
        shape: vec![query.shape()[0].clone(), Extent::Fixed(Dim::lit(indexer.selected_pool_count()))],
        dtype: INDEX_STANDIN_DTYPE,
    };
    let math = OpMath::ScoreAndSelectPools { tokens_per_pool: indexer.tokens_per_pool, count: indexer.selected_pool_count() };
    dsl::record_op_with_math(name, Box::new(op_description), math, vec![query, weights, pool_keys], vec![output], vec![])[0]
}

struct PrefillIndexerOpDescription {
    logits: DsaMqaLogitsPrefillKernelConfig,
    topk: DsaTopkPrefillKernelConfig,
    indexer: KpoolIndexer,
}

impl OpDescription for PrefillIndexerOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_prefill_indexer {:?} {:?} {:?}", self.logits, self.topk, self.indexer)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["query", "weights", "pool_keys"], writes: &["indices"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let logits_name = format!("{name}.mqa_logits_prefill");
        let topk_name = format!("{name}.topk_prefill");
        let mut logits_config = self.logits.clone();
        logits_config.backends = backend_defaults.backends_for::<DsaMqaLogitsPrefillSpec>(call_name, logits_config.compute_dtype())?;
        let mut topk_config = self.topk.clone();
        topk_config.backends = backend_defaults.backends_for::<DsaTopkPrefillSpec>(call_name, topk_config.compute_dtype())?;
        let logits_kernel = DsaMqaLogitsPrefillKernel::build(logits_name.clone(), logits_config, bridge)?;
        let topk_kernel = DsaTopkPrefillKernel::build(topk_name.clone(), topk_config, bridge)?;
        // 打包多个请求的块只能用接受 row starts 的 backend；全部候选都接受时不需要单独的 kernel。
        let backends = topk_kernel.config.backends.clone();
        let packed_backends: Vec<&'static str> = backends.iter().copied().filter(|&backend| takes_row_starts(backend)).collect();
        if packed_backends.is_empty() {
            return Err(BuildError::NoBackendForLaunch {
                kind: "dsa_topk_prefill",
                role: topk_name.clone(),
                backends,
                launch: "a launch packing several requests (row starts)",
            });
        }
        let packed_topk_kernel = if packed_backends.len() < backends.len() {
            let config = DsaTopkPrefillKernelConfig { backends: packed_backends, ..topk_kernel.config.clone() };
            Some(DsaTopkPrefillKernel::build(format!("{topk_name}.packed"), config, bridge)?)
        } else {
            None
        };
        Ok(Box::new(BuiltPrefillIndexerOp {
            logits_name,
            logits_kernel,
            topk_name,
            topk_kernel,
            packed_topk_kernel,
            plan: self.indexer.prefill_plan(),
        }))
    }
}

struct BuiltPrefillIndexerOp {
    logits_name: String,
    logits_kernel: DsaMqaLogitsPrefillKernel,
    topk_name: String,
    topk_kernel: DsaTopkPrefillKernel,
    /// 打包多个请求的块用的 top-k：只保留接受 row starts 的候选 backend。全部候选都接受时为 None。
    packed_topk_kernel: Option<DsaTopkPrefillKernel>,
    plan: PrefillIndexerPlan,
}

impl BuiltOp for BuiltPrefillIndexerOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            builder.leaf(self.logits_name.clone(), self.logits_kernel.kind(), self.logits_kernel.describe_config()),
            builder.leaf(self.topk_name.clone(), self.topk_kernel.kind(), self.topk_kernel.describe_config()),
        ])
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        if !active {
            // 两个 slot 写零；Input 是这一迭代的分块，只在记录 Input 时规划（不求时）。
            let shapes = || SlotInput::from(DsaIndexerPrefillLog {
                prefill_query_key_pairs: indexer_chunks(batch, &self.plan).iter().map(|chunk| (chunk.query_count, chunk.key_count)).collect(),
            });
            evaluator.push(LeafMetrics::ZERO, shapes);
            evaluator.push(LeafMetrics::ZERO, shapes);
            return;
        }
        let chunks = indexer_chunks(batch, &self.plan);
        let mut logits_metrics = LeafMetrics::ZERO;
        let mut topk_metrics = LeafMetrics::ZERO;
        for chunk in &chunks {
            logits_metrics.add_fanin(self.logits_kernel.eval(&DsaMqaLogitsPrefillKernelInput { num_queries: chunk.query_count, num_keys: chunk.key_count }));
            let input = DsaTopkPrefillKernelInput { num_queries: chunk.query_count, num_keys: chunk.key_count };
            topk_metrics.add_fanin(match (&self.packed_topk_kernel, chunk.single_request) {
                (Some(packed_kernel), false) => {
                    // 打包块用 packed kernel；backend 下标换回完整候选列表里的位置。
                    let mut metrics = packed_kernel.eval(&input);
                    let picked = packed_kernel.config.backends.get(usize::from(metrics.backend_index));
                    metrics.backend_index = self.topk_kernel.config.backends.iter().position(|backend| Some(backend) == picked)
                        .map_or(LeafMetrics::NO_BACKEND, |index| index as u8);
                    metrics
                }
                _ => self.topk_kernel.eval(&input),
            });
        }
        let shapes = || SlotInput::from(DsaIndexerPrefillLog { prefill_query_key_pairs: chunks.iter().map(|chunk| (chunk.query_count, chunk.key_count)).collect() });
        evaluator.push(logits_metrics, shapes);
        evaluator.push(topk_metrics, shapes);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        !indexer_chunks(batch, &self.plan).is_empty()
    }
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<SlotLaunches> {
        let chunks = indexer_chunks(batch, &self.plan);
        let restricted_backends = match &self.packed_topk_kernel {
            Some(packed_kernel) if slot == 1 => chunks.iter().enumerate().filter(|(_, chunk)| !chunk.single_request)
                .map(|(index, _)| (index, packed_kernel.config.backends.clone())).collect(),
            _ => Vec::new(),
        };
        let inputs = chunks.iter()
            .map(|chunk| match slot {
                0 => DsaMqaLogitsPrefillKernelInput { num_queries: chunk.query_count, num_keys: chunk.key_count }.into(),
                _ => DsaTopkPrefillKernelInput { num_queries: chunk.query_count, num_keys: chunk.key_count }.into(),
            })
            .collect();
        Some(SlotLaunches { inputs, repeat: 1, restricted_backends })
    }
}

/// 这一迭代 prefill indexer 的分块：不需要跑 indexer 时为空。
fn indexer_chunks(batch: &IterationBatch, plan: &PrefillIndexerPlan) -> Vec<IndexerChunk> {
    if plan.scores_every_prefill || prefill_indexer_rows(batch, plan.index_topk) > 0 {
        plan_indexer_chunks(&batch.prefill_chunk_pairs, plan)
    } else {
        Vec::new()
    }
}

/// prefill indexer 要跑的行：某个 prefill 请求的上下文超过 index_topk 时是全部 prefill token，否则 0。
fn prefill_indexer_rows(batch: &IterationBatch, index_topk: u32) -> u32 {
    let needed = batch.prefill_chunk_pairs.iter().any(|&(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens > index_topk);
    if needed { batch.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).sum() } else { 0 }
}

/// 一次 prefill indexer launch：多少行 query、按多少个 key 计价、是否只含一个请求。
#[derive(Clone, Copy, Debug)]
struct IndexerChunk {
    query_count: u32,
    key_count: u32,
    single_request: bool,
    /// 打分之前拷成连续一份的池数：一包请求只在第一个切片拷一次，之后的切片接着用，是 0。
    gathered_pools: u32,
}

/// 照原 worklet 的 `plan_indexer_chunks`：先把请求按 key 工作区和 logits 预算打包，再把每个包的行按预算切片。
fn plan_indexer_chunks(pairs: &[(u32, u32)], plan: &PrefillIndexerPlan) -> Vec<IndexerChunk> {
    let tokens_per_pool = plan.tokens_per_pool;
    let max_logits_elems = plan.max_logits_bytes / u64::from(DType::Fp32.size_bytes());
    let max_keys = PREFILL_KEY_WORKSPACE_PER_MODEL_LEN * u64::from(plan.max_model_len);
    let pool_count = |&(prefix_tokens, appended_tokens): &(u32, u32)| u64::from((prefix_tokens + appended_tokens) / tokens_per_pool);
    let mut chunks = Vec::new();
    let mut end = 0;
    while end < pairs.len() {
        let start = end;
        let (mut query_count, mut key_count) = (0_u64, 0_u64);
        while end < pairs.len() {
            let (next_query_count, next_pool_count) = (query_count + u64::from(pairs[end].1), key_count + pool_count(&pairs[end]));
            if next_pool_count > max_keys || next_query_count * next_pool_count > max_logits_elems {
                break;
            }
            (query_count, key_count) = (next_query_count, next_pool_count);
            end += 1;
        }
        if end == start {
            (query_count, key_count) = (u64::from(pairs[end].1), pool_count(&pairs[end]));
            end += 1;
        }
        if key_count == 0 {
            continue;
        }
        let packed_requests = &pairs[start..end];
        let max_slice_query_count = (max_logits_elems / key_count).max(1);
        let mut offset = 0;
        while offset < query_count {
            let slice_query_count = max_slice_query_count.min(query_count - offset);
            let gathered_pools = if offset == 0 { u32::try_from(key_count).expect("prefill indexer pools overflow u32") } else { 0 };
            chunks.push(IndexerChunk { gathered_pools, ..indexer_chunk(packed_requests, offset, slice_query_count, tokens_per_pool) });
            offset += slice_query_count;
        }
    }
    chunks
}

/// 一个切片：行 [offset, offset + slice_query_count)。key 数取成同样多 (行, 池) 对的池化因果三角形（倒数第 i 行少看
/// ceil(i / tokens_per_pool) 个池）；一个请求、结尾落在池边界上时就是它的池数。
fn indexer_chunk(packed_requests: &[(u32, u32)], offset: u64, slice_query_count: u64, tokens_per_pool: u32) -> IndexerChunk {
    let mut pooled_pairs = 0_u64;
    let mut first_row = 0_u64;
    for &(prefix_tokens, appended_tokens) in packed_requests {
        let low = offset.max(first_row);
        let high = (offset + slice_query_count).min(first_row + u64::from(appended_tokens));
        if low < high {
            let from = u64::from(prefix_tokens) + low - first_row;
            let to = u64::from(prefix_tokens) + high - first_row;
            pooled_pairs += pool_prefix_sum(to as u32, tokens_per_pool) - pool_prefix_sum(from as u32, tokens_per_pool);
        }
        first_row += u64::from(appended_tokens);
    }
    let missing_pairs = pool_prefix_sum(slice_query_count as u32 + tokens_per_pool - 2, tokens_per_pool);
    let key_count = (pooled_pairs + missing_pairs).div_ceil(slice_query_count);
    // 三角形装得下的行数有上限；几个新请求打包成一块时会碰到。
    let least_key_count = (slice_query_count / u64::from(tokens_per_pool)).max(1);
    IndexerChunk {
        query_count: u32::try_from(slice_query_count).expect("prefill indexer query_count overflow u32"),
        key_count: u32::try_from(key_count.max(least_key_count)).expect("prefill indexer key_count overflow u32"),
        single_request: packed_requests.len() == 1,
        gathered_pools: 0,
    }
}

/// 位置 0..count 的每个 query 能看到的池数之和。
fn pool_prefix_sum(count: u32, kpool: u32) -> u64 {
    let (count, kpool) = (u64::from(count), u64::from(kpool));
    let (whole_pools, remainder) = (count / kpool, count % kpool);
    kpool * whole_pools * whole_pools.saturating_sub(1) / 2 + whole_pools * (remainder + 1)
}

// ───────────────────────── kpool 稀疏 MLA ─────────────────────────

/// 稀疏 MLA 的形状和物理约定（照原 worklet；字符串是 vLLM GLM-5.3 的 cache / page table 约定）。
#[derive(Clone, Debug)]
pub struct KpoolSparseMla {
    pub heads: Dim,
    pub latent_dim: Dim,
    pub rope_dim: Dim,
    pub selected_k: u32,
    pub index_topk: u32,
    pub index_kpool: u32,
    pub softmax_scale_denominator: u32,
    pub cache_dtype: DType,
    /// latent KV 转成 cache_dtype 时除以它。只进 `math`。
    pub cache_scale: f64,
    pub cache_block_size: u32,
    pub max_model_len: u32,
    /// decode 行的 page table 由这个 op 之外的融合 kernel 建：index remap 只算 prefill 行。
    pub decode_remap_elsewhere: bool,
    /// query 只有 ShardQ 分给这个 rank 的 prefill 行（按行号升序、全部头）。只进 `math`。
    pub query_is_shard: bool,
}

/// 每个请求的 latent KV：[Requests, max_model_len, latent]。
pub fn mla_cache(name: &str, attention: &KpoolSparseMla) -> Tensor {
    let shape = vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(Dim::param("max_model_len", attention.max_model_len)), Extent::Fixed(attention.latent_dim.clone())];
    dsl::request_state(name, shape, attention.cache_dtype)
}

/// 把 rows 这些行（[`RowCountSource::Tokens`]，或 decode 行已由融合 kernel 写了时的 [`RowCountSource::PrefillTokens`]）的 latent KV 原地写进
/// cache（[`mla_cache`]）。引擎在 q 吸收之前写。
pub fn mla_cache_append(name: &str, latent_kv: Tensor, cache: Tensor, rows: RowCountSource, attention: &KpoolSparseMla) {
    let op_description = KpoolMlaCacheAppendOpDescription {
        config: MlaCacheAppendKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            kv_lora_rank: attention.latent_dim.clone(),
            rope_dim: attention.rope_dim.clone(),
            block_size: attention.cache_block_size,
            input_dtype: latent_kv.dtype(),
            kv_dtype: attention.cache_dtype,
            cache_format: "plain".into(),
        },
        rows,
    };
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::WriteLatentCache { cache_scale: attention.cache_scale }, vec![latent_kv, cache], vec![], vec![cache]);
}

struct KpoolMlaCacheAppendOpDescription {
    config: MlaCacheAppendKernelConfig,
    rows: RowCountSource,
}

impl OpDescription for KpoolMlaCacheAppendOpDescription {
    fn fold_key(&self) -> String {
        format!("mla_cache_append {:?} num_tokens={:?}", self.config, self.rows)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["latent_kv", "cache"], writes: &["cache"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MlaCacheAppendSpec>(call_name, config.compute_dtype())?;
        let kernel = MlaCacheAppendKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltKpoolMlaCacheAppendOp { name, kernel, rows: self.rows }))
    }
}

struct BuiltKpoolMlaCacheAppendOp {
    name: String,
    kernel: MlaCacheAppendKernel,
    rows: RowCountSource,
}

impl BuiltOp for BuiltKpoolMlaCacheAppendOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_tokens = batch.resolve_row_count(self.rows);
        eval_atomic_op(&self.kernel, MlaCacheAppendKernelInput { num_tokens }, active && num_tokens > 0, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        batch.resolve_row_count(self.rows) > 0
    }
    /// vLLM `csrc/cache_kernels.cu`, `concat_and_cache_mla`: one launch on its operands.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (query.backend == "vllm_cuda").then(Vec::new)
    }
}

/// 按 indexer 选出的 token 做稀疏 attention，k 和 v 都从 cache 读（[`mla_cache_append`] 先写）。token_indices 见 [`token_indices`]；
/// decode 行的 page table 由别的 kernel 建好时（[`KpoolSparseMla::decode_remap_elsewhere`]）另给 decode_page_table。
/// query 是 fp8 的 [rows, heads·latent]；输出同 shape，output_dtype。query 只有 decode 行（[`RowCountSource::DecodeRequests`]）时，混合批次也只算它们。
pub fn kpool_sparse_mla(name: &str, query: Tensor, token_indices: Tensor, decode_page_table: Option<Tensor>, cache: Tensor, output_dtype: DType, attention: &KpoolSparseMla) -> Tensor {
    assert_eq!(decode_page_table.is_some(), attention.decode_remap_elsewhere, "{name}: decode_page_table 和 decode_remap_elsewhere 不一致");
    let query_info = dsl::tensor_info(query);
    assert_eq!(query_info.last_fixed_dimension().get(), attention.heads.get() * attention.latent_dim.get(), "{name}: query 宽度应为 heads·latent");
    let op_description = KpoolSparseMlaOpDescription {
        config: Glm53KpoolSparseMlaConfig {
            sparse_attention_backends: Vec::new(),
            index_remap_backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: attention.heads.clone(),
            latent_dim: attention.latent_dim.clone(),
            rope_dim: attention.rope_dim.clone(),
            selected_k: attention.selected_k,
            index_topk: attention.index_topk,
            index_kpool: attention.index_kpool,
            softmax_scale_denominator: attention.softmax_scale_denominator,
            q_dtype: query_info.dtype,
            cache_dtype: attention.cache_dtype,
            output_dtype,
            index_dtype: "int32".into(),
            index_distribution: "unique_scattered_pages".into(),
            cache_layout: "hnd_paged_mqa_fp8_latent".into(),
            mla_cache_block_size: attention.cache_block_size,
            page_table_mapping: "interleaved_requests".into(),
            max_model_len: attention.max_model_len,
        },
        decode_remap_elsewhere: attention.decode_remap_elsewhere,
        decode_rows_only: query_info.row_count_source() == RowCountSource::DecodeRequests,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: query_info.shape.clone(), dtype: output_dtype };
    let rows = match query_info.row_count_source() {
        _ if attention.query_is_shard => SparseMlaRows::PrefillShard,
        RowCountSource::DecodeRequests => SparseMlaRows::Decode,
        _ => SparseMlaRows::All,
    };
    let math = OpMath::SparseMla { softmax_scale: 1.0 / f64::from(attention.softmax_scale_denominator), cache_scale: attention.cache_scale, rows };
    let reads = [query, token_indices, cache].into_iter().chain(decode_page_table).collect();
    dsl::record_op_with_math(name, Box::new(op_description), math, reads, vec![output], vec![])[0]
}

struct KpoolSparseMlaOpDescription {
    config: Glm53KpoolSparseMlaConfig,
    decode_remap_elsewhere: bool,
    decode_rows_only: bool,
}

impl OpDescription for KpoolSparseMlaOpDescription {
    fn fold_key(&self) -> String {
        format!("glm53_kpool_sparse_mla {:?} decode_remap_elsewhere={} decode_rows_only={}", self.config, self.decode_remap_elsewhere, self.decode_rows_only)
    }
    fn operand_names(&self) -> OperandNames {
        let reads: &[&str] = if self.decode_remap_elsewhere { &["query", "token_indices", "cache", "decode_page_table"] } else { &["query", "token_indices", "cache"] };
        OperandNames { reads, writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        // 内部两个 kernel 各查一次。compute dtype 照 Glm53KpoolSparseMlaOp 建 config 的规则：稀疏 attention 是 q_dtype，
        // index remap 没有 compute dtype。
        let mut config = self.config.clone();
        config.sparse_attention_backends = backend_defaults.backends_for::<DsaSparseMlaAttentionSpec>(call_name, Some(config.q_dtype))?;
        config.index_remap_backends = backend_defaults.backends_for::<DsaSparseIndexRemapSpec>(call_name, None)?;
        let max_prefill_rows_per_launch = Glm53KpoolSparseMlaOp::resolve_config(&config)?.prefill.max_queries_per_launch();
        Ok(Box::new(BuiltKpoolSparseMlaOp {
            op: Glm53KpoolSparseMlaOp::build(name, config.clone(), bridge)?,
            index_topk: self.config.index_topk,
            index_kpool: self.config.index_kpool,
            selected_k: self.config.selected_k,
            max_model_len: self.config.max_model_len,
            cache_block_size: self.config.mla_cache_block_size,
            max_prefill_rows_per_launch,
            decode_remap_elsewhere: self.decode_remap_elsewhere,
            decode_rows_only: self.decode_rows_only,
        }))
    }
}

struct BuiltKpoolSparseMlaOp {
    op: Glm53KpoolSparseMlaOp,
    decode_remap_elsewhere: bool,
    decode_rows_only: bool,
    // 下面几项只给谓词不成立时构造 Input 用，取值同原 op 的 build。
    index_topk: u32,
    index_kpool: u32,
    selected_k: u32,
    /// 一次 prefill launch 最多多少行（backend 有上限时）。
    max_prefill_rows_per_launch: Option<u32>,
    max_model_len: u32,
    cache_block_size: u32,
}

impl BuiltOp for BuiltKpoolSparseMlaOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.op.compile(builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let prefill_query_cache_pairs = self.prefill_query_cache_pairs(batch);
        if !active {
            // 三个 slot 写零；Input 第一次被要的时候才推（只在记录 Input 时），三个 slot 共用一份。
            let slot_inputs = OnceCell::new();
            let slot_inputs = || slot_inputs.get_or_init(|| self.inactive_slot_inputs(&prefill_query_cache_pairs, &decode_row_contexts(batch)));
            evaluator.push(LeafMetrics::ZERO, || slot_inputs().index_remap.clone().into());
            evaluator.push(LeafMetrics::ZERO, || slot_inputs().prefill.clone().into());
            evaluator.push(LeafMetrics::ZERO, || slot_inputs().decode.clone().into());
            return;
        }
        let input = Glm53KpoolSparseMlaInput {
            prefill_query_cache_pairs,
            decode_context_lens: decode_row_contexts(batch),
            decode_remap_elsewhere: self.decode_remap_elsewhere,
        };
        self.op.eval(&input, evaluator);
    }
    /// 有 prefill 的迭代里 decode 行和 prefill 行一起发射（第 1 个 slot），没有单独的 decode launch。
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        let (has_prefill, has_decode) = (!self.prefill_query_cache_pairs(batch).is_empty(), batch.decode_request_count() > 0);
        [has_prefill || has_decode, has_prefill, has_decode && !has_prefill][slot]
    }
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<SlotLaunches> {
        let launch = |num_queries: u32, num_cache_tokens: u32| SlotInput::from(DsaSparseMlaAttentionKernelInput { num_queries, num_cache_tokens });
        let inputs = || self.inactive_slot_inputs(&self.prefill_query_cache_pairs(batch), &batch.decode_kv_lens());
        let inputs = match slot {
            1 => inputs().prefill.prefill_query_cache_pairs.iter().map(|&(rows, cache_tokens)| launch(rows, cache_tokens)).collect(),
            2 => vec![launch(batch.decode_request_count(), inputs().decode.projected_context)],
            _ => return None,
        };
        Some(SlotLaunches { inputs, repeat: 1, restricted_backends: Vec::new() })
    }
    /// The page table the remap hands to attention (vLLM `v1/attention/backends/mla/sparse_utils.py`: indices, valid counts and
    /// safe lengths, int32), attention's own workspace at vLLM's default size (`flashinfer_mla_sparse.py`), and the counters
    /// FlashInfer allocates per launch (`utils.py`, `get_trtllm_gen_multi_ctas_kv_counter_bytes`), which must be zero on entry.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        let prefill_rows: u32 = self.prefill_query_cache_pairs(query.batch).iter().map(|&(rows, _)| rows).sum();
        let decode_rows = decode_row_contexts(query.batch).len() as u32;
        let rows = u64::from(prefill_rows + decode_rows);
        match (query.slot, query.backend) {
            (0, "vllm_triton") => {
                let remapped = if self.decode_remap_elsewhere { u64::from(prefill_rows) } else { rows };
                Some(vec![
                    Workspace::during_launch("page_table", remapped * (u64::from(self.selected_k) + 2) * 4),
                    block_table_workspace(query.batch, self.max_model_len, self.index_kpool, self.cache_block_size),
                ])
            }
            (1 | 2, "flashinfer_trtllm_fp8") => {
                let config = &self.op.decode.config;
                let launch_rows = self.max_prefill_rows_per_launch.map_or(rows, |most| rows.min(u64::from(most)));
                let counters = (launch_rows * u64::from(config.num_heads.get())).max(u64::from(sm_count(&config.gpu_name)?)).next_multiple_of(8);
                Some(vec![
                    Workspace::shared("fi_sparse_mla", 394 << 20, WorkspaceKind::FixedAddress),
                    Workspace::during_launch("multi_cta_counters", counters * 4).zeroed(),
                ])
            }
            _ => None,
        }
    }
}

/// The engine's block table (vLLM `v1/worker/block_table.py`): an int32 per request and page, one for the pool cache and the MLA cache
/// of every layer (`models/glm5next/common/attention.py`, `Glm5NextIndexerCache`). A page holds `pools_per_page` pools, which is what
/// DeepGEMM takes; the MLA cache's page is then `pools_per_page · tokens_per_pool` tokens. The engine allocates the rows of its
/// request limit (`max_num_reqs`); here they are the requests of this batch.
fn block_table_workspace(batch: &IterationBatch, max_model_len: u32, tokens_per_pool: u32, pools_per_page: u32) -> Workspace {
    let pages = max_model_len.div_ceil(tokens_per_pool * pools_per_page);
    let requests = batch.resolve_row_count(RowCountSource::Requests);
    Workspace::shared("block_table", u64::from(requests) * u64::from(pages) * 4, WorkspaceKind::Persistent)
}

/// 每个 decode 行自己看到的上下文长度：一个请求的各行是它末尾的 query_len 个位置。
fn decode_row_contexts(batch: &IterationBatch) -> Vec<u32> {
    batch.decode_requests.iter().flat_map(|request| request.kv_len + 1 - request.query_len..=request.kv_len).collect()
}

/// kpool 稀疏 MLA 三个 slot 的 Input（谓词不成立时记录用）。
struct KpoolSparseMlaSlotInputs {
    index_remap: DsaSparseIndexRemapKernelInput,
    prefill: DsaSparseMlaPrefillLog,
    decode: DsaSparseMlaDecodeLog,
}

impl BuiltKpoolSparseMlaOp {
    /// 每个 prefill 请求的 (query 行数, 上下文长度)；只算 decode 行时是空的。
    fn prefill_query_cache_pairs(&self, batch: &IterationBatch) -> Vec<(u32, u32)> {
        if self.decode_rows_only {
            return Vec::new();
        }
        batch.prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| (appended_tokens, prefix_tokens + appended_tokens)).collect()
    }

    /// 照 `op/attention/glm53_kpool_sparse_mla.rs` 的 `derive_shape` 推三个 slot 的 Input，不求时。
    /// 行的顺序同 vLLM：decode 行在前、prefill 行在后；prefill 的行按 launch 上限依次装满，每次 launch 合成一格
    /// (行数, 等效 cache 长度)；有 prefill 的迭代没有单独的 decode launch。
    fn inactive_slot_inputs(&self, prefill_query_cache_pairs: &[(u32, u32)], decode_context_lens: &[u32]) -> KpoolSparseMlaSlotInputs {
        let (index_topk, index_kpool) = (self.index_topk, self.index_kpool);
        let max_rows_per_launch = self.max_prefill_rows_per_launch.map_or(u64::MAX, u64::from);
        let (mut row_count, mut decode_valid_count): (u64, u64) = (0, 0);
        let mut total_valid_count: u64 = 0;
        // 正在装的 launch 的 (行数, 有效槽数)，和装满（或结束）的 launch。
        let (mut launch_rows, mut launch_valid_count) = (0_u64, 0_u64);
        let mut launches: Vec<(u64, u64)> = Vec::new();
        for (request, &context) in decode_context_lens.iter().enumerate() {
            assert!(context > 0, "invalid Glm53KpoolSparseMlaInput: decode request {request} context must be positive");
            let valid_count = u64::from(pooled_valid_count(context, index_topk, index_kpool));
            row_count += 1;
            total_valid_count += valid_count;
            decode_valid_count += valid_count;
            launch_rows += 1;
            launch_valid_count += valid_count;
            if launch_rows == max_rows_per_launch {
                launches.push((launch_rows, launch_valid_count));
                (launch_rows, launch_valid_count) = (0, 0);
            }
        }
        for (request, &(query_count, context)) in prefill_query_cache_pairs.iter().enumerate() {
            assert!(query_count > 0 && query_count <= context,
                "invalid Glm53KpoolSparseMlaInput: prefill request {request} requires 0 < Q <= S, got ({query_count}, {context})");
            row_count += u64::from(query_count);
            // 这个请求的行看到的因果长度是 first..=context，在 launch 装满处切开。
            let mut first_span = context - query_count + 1;
            while first_span <= context {
                let taken_rows = (max_rows_per_launch - launch_rows).min(u64::from(context - first_span + 1)) as u32;
                let valid_count = pooled_valid_total(first_span, first_span + taken_rows - 1, index_topk, index_kpool);
                total_valid_count += valid_count;
                launch_rows += u64::from(taken_rows);
                launch_valid_count += valid_count;
                if launch_rows == max_rows_per_launch {
                    launches.push((launch_rows, launch_valid_count));
                    (launch_rows, launch_valid_count) = (0, 0);
                }
                first_span += taken_rows;
            }
        }
        if launch_rows > 0 {
            launches.push((launch_rows, launch_valid_count));
        }
        let row_count = u32::try_from(row_count).expect("invalid Glm53KpoolSparseMlaInput: query-row count exceeds u32");
        let has_prefill = !prefill_query_cache_pairs.is_empty();
        let prefill_launches: Vec<DsaSparseMlaAttentionKernelInput> = if has_prefill {
            launches.iter().map(|&(rows, valid_count)| combined_causal_query(rows as u32, valid_count, self.selected_k)).collect()
        } else {
            Vec::new()
        };
        let decode_context = decode_context_lens.iter().copied().max().filter(|_| !has_prefill);
        let decode_rows = decode_context_lens.len() as u32;
        let remap_valid_count = if self.decode_remap_elsewhere { total_valid_count - decode_valid_count } else { total_valid_count };
        KpoolSparseMlaSlotInputs {
            index_remap: DsaSparseIndexRemapKernelInput {
                num_queries: if self.decode_remap_elsewhere { row_count - decode_rows } else { row_count },
                total_valid_count: remap_valid_count,
                workspace_query_rows: 0,
            },
            prefill: DsaSparseMlaPrefillLog {
                prefill_query_cache_pairs: prefill_launches.iter().map(|launch| (launch.num_queries, launch.num_cache_tokens)).collect(),
            },
            decode: DsaSparseMlaDecodeLog { context_lens: decode_context_lens.to_vec(), decode_next_n: 1, projected_context: decode_context.unwrap_or(0) },
        }
    }
}

// 下面四个函数逐字照搬 `op/attention/glm53_kpool_sparse_mla.rs` 的同名私有函数（只改了变量名）。

/// 一次 launch 的 query_count 行合成一格 `CausalTail` query：选 cache 长度，使因果尾部的槽数尽量接近 target_slot_count。
/// 槽数随 cache 长度单调增（从 Q(Q+1)/2 到 Q·cap），所以二分查找。
fn combined_causal_query(query_count: u32, target_slot_count: u64, cap: u32) -> DsaSparseMlaAttentionKernelInput {
    let (mut low, mut high) = (query_count, query_count + cap - 1);
    while low < high {
        let middle = low + (high - low) / 2;
        if causal_tail_slots(query_count, middle, cap) >= target_slot_count {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    let above = causal_tail_slots(query_count, low, cap).abs_diff(target_slot_count);
    let below = (low > query_count).then(|| causal_tail_slots(query_count, low - 1, cap).abs_diff(target_slot_count));
    let num_cache_tokens = match below {
        Some(below) if below < above => low - 1,
        _ => low,
    };
    DsaSparseMlaAttentionKernelInput { num_queries: query_count, num_cache_tokens }
}

/// query_count 行、结束在 cache_token_count 的因果尾部，每行最多 cap 个槽：槽数之和（`CausalTail` 编码读的量）。
fn causal_tail_slots(query_count: u32, cache_token_count: u32, cap: u32) -> u64 {
    let first = u64::from(cache_token_count - query_count + 1);
    let last = u64::from(cache_token_count);
    let cap = u64::from(cap);
    if first >= cap {
        return (last - first + 1) * cap;
    }
    let ramp_last = last.min(cap);
    let ramp = (first + ramp_last) * (ramp_last - first + 1) / 2;
    ramp + (last - ramp_last) * cap
}

/// 因果位置 span（从 1 起）的一行在 kpool 规则下读的槽数。
fn pooled_valid_count(span: u32, index_topk: u32, index_kpool: u32) -> u32 {
    span.min(index_topk + span % index_kpool)
}

/// [`pooled_valid_count`] 在 first..=last 上的和：span ≤ index_topk 和 span ≥ index_topk + index_kpool 两段用闭式，
/// 中间不到 index_kpool 个 span 逐个加。
fn pooled_valid_total(first: u32, last: u32, index_topk: u32, index_kpool: u32) -> u64 {
    let (first, last) = (u64::from(first), u64::from(last));
    let (topk, kpool) = (u64::from(index_topk), u64::from(index_kpool));
    // span % kpool 在 count 以下各 span 上的和。
    let remainders_below = |count: u64| {
        let partial = count % kpool;
        count / kpool * (kpool * (kpool - 1) / 2) + partial * partial.saturating_sub(1) / 2
    };
    let mut total = 0;
    let ramp_last = last.min(topk);
    if first <= ramp_last {
        total += (first + ramp_last) * (ramp_last - first + 1) / 2;
    }
    let pooled_first = first.max(topk + kpool);
    if pooled_first <= last {
        total += (last - pooled_first + 1) * topk + remainders_below(last + 1) - remainders_below(pooled_first);
    }
    for span in first.max(topk + 1)..=last.min(topk + kpool - 1) {
        total += u64::from(pooled_valid_count(span as u32, index_topk, index_kpool));
    }
    total
}

/// The `topk_decode` backends that run past [`COOPERATIVE_MAX_ROWS`] behind
/// the cooperative kernel. `vllm_cuda` (persistent_topk) is the fork's "auto"
/// chain. `deep_select` there is the same chain with its long-row kernel
/// swapped, not the fork's explicit `deep_select` setting, which runs every
/// batch on DeepSelect. Any other backend runs every batch on itself.
pub(crate) const LONG_ROW_BACKENDS: [&str; 2] = ["vllm_cuda", "deep_select"];

/// Rows of the one-wave uniform launch `eval_decode_topk` prices each row
/// from: below the SM count, so the measured batch axis does not straddle a
/// wave edge (next_n 4 at 32 requests, next_n 8 at 16, both grid knots).
pub(crate) const TOPK_WAVE_ROWS: u32 = 128;

/// Greedy in-order dispatch of each request's `next_n` rows onto `slots`
/// parallel slots, a row costing `row_ms(pools)`; the makespan.
pub(crate) fn list_schedule_ms(
    pools: impl Iterator<Item = u32>,
    next_n: u32,
    slots: u32,
    mut row_ms: impl FnMut(u32) -> f64,
) -> f64 {
    // Each row goes to an earliest-free slot. Which of two equally free
    // slots takes it cannot change the multiset of free times, so the
    // makespan is the same for any such pick. A winner tree over the slots
    // keeps, in each node, the earliest free time below it and its slot, so
    // the pick is the root and a row replays one leaf-to-root path, each
    // step comparing two adjacent siblings. Free times start at +0.0 and
    // only grow by non-negative costs, so their bits order them as
    // `total_cmp` does.
    let slots = slots as usize;
    let leaves = slots.next_power_of_two();
    // Node `i` has children `2i` and `2i + 1`; leaf `slot` is node `leaves + slot`.
    let mut time = vec![u64::MAX; 2 * leaves];
    let mut slot_of = vec![0u32; 2 * leaves];
    for slot in 0..leaves {
        slot_of[leaves + slot] = slot as u32;
    }
    // The first wave: while a slot is still untouched at +0.0, it is an
    // earliest-free one, so row `i` of the first `slots` rows takes slot `i`
    // (0.0 + cost is the cost) and the tree is built once after it.
    let mut pools = pools;
    let mut pending = (0u32, 0.0f64);
    let mut filled = 0;
    'wave: while filled < slots {
        let Some(pools) = pools.next() else { break };
        let cost = row_ms(pools);
        for row in 0..next_n {
            if filled == slots {
                pending = (next_n - row, cost);
                break 'wave;
            }
            time[leaves + filled] = (0.0f64 + cost).to_bits();
            filled += 1;
        }
    }
    for slot in filled..slots {
        time[leaves + slot] = 0.0f64.to_bits();
    }
    let settle = |time: &mut [u64], slot_of: &mut [u32], node: usize| {
        let left = 2 * node;
        let pick = if time[left + 1] < time[left] {
            left + 1
        } else {
            left
        };
        time[node] = time[pick];
        slot_of[node] = slot_of[pick];
    };
    for node in (1..leaves).rev() {
        settle(&mut time, &mut slot_of, node);
    }
    let (left_over, left_over_cost) = pending;
    let rows = std::iter::once((left_over, left_over_cost))
        .chain(pools.map(|pools| (next_n, row_ms(pools))));
    for (count, cost) in rows {
        for _ in 0..count {
            let slot = if leaves == 1 { 0 } else { slot_of[1] as usize };
            let mut node = leaves + slot;
            time[node] = (f64::from_bits(time[node]) + cost).to_bits();
            node /= 2;
            while node >= 1 {
                settle(&mut time, &mut slot_of, node);
                node /= 2;
            }
        }
    }
    time[leaves..leaves + slots]
        .iter()
        .map(|&bits| f64::from_bits(bits))
        .fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::unison::batch::DecodeRequest;

    /// Catches a decode top-k that prices a batch past one wave at its longest
    /// row (each slot then holds one row) or at the total work over the slots
    /// (ignoring that one long row bounds the makespan).
    #[test]
    fn decode_topk_list_schedules_rows_onto_slots() {
        let row_ms = |pools: u32| f64::from(pools);
        // Two slots, two rows per request: each slot takes 10, 1, 1.
        assert_eq!(list_schedule_ms([10, 1, 1].into_iter(), 2, 2, row_ms), 12.0);
        // One long request on its own slot bounds the makespan.
        assert_eq!(
            list_schedule_ms([1, 1, 1, 20].into_iter(), 1, 2, row_ms),
            21.0
        );
        assert_eq!(list_schedule_ms(std::iter::empty(), 4, 148, row_ms), 0.0);
    }

    /// The winner tree matches a heap of f64 slots (the previous
    /// implementation) bit for bit, ties and one slot included.
    #[test]
    fn decode_topk_list_schedule_matches_a_heap() {
        use std::collections::BinaryHeap;
        struct Free(f64);
        impl Ord for Free {
            fn cmp(&self, other: &Self) -> std::cmp::Ordering {
                other.0.total_cmp(&self.0)
            }
        }
        impl PartialOrd for Free {
            fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
                Some(self.cmp(other))
            }
        }
        impl PartialEq for Free {
            fn eq(&self, other: &Self) -> bool {
                self.cmp(other).is_eq()
            }
        }
        impl Eq for Free {}
        let heap_ms = |pools: &[u32], next_n: u32, slots: u32, row_ms: &dyn Fn(u32) -> f64| {
            let mut heap: BinaryHeap<Free> = (0..slots).map(|_| Free(0.0)).collect();
            for &pools in pools {
                let cost = row_ms(pools);
                for _ in 0..next_n {
                    heap.peek_mut().unwrap().0 += cost;
                }
            }
            heap.into_iter().map(|free| free.0).fold(0.0, f64::max)
        };
        let row_ms = |pools: u32| (f64::from(pools) * 0.0137 + 0.001).max(0.0);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        for case in 0..400u32 {
            let slots = [1, 2, 3, 7, 64, 148, 170][case as usize % 7];
            let next_n = 1 + case % 8;
            let len = (case * 37) % 900;
            let pools: Vec<u32> = (0..len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    // Few distinct values, so slots tie often.
                    (state % 40) as u32 * if case % 3 == 0 { 1 } else { 97 }
                })
                .collect();
            let tree = list_schedule_ms(pools.iter().copied(), next_n, slots, row_ms);
            let heap = heap_ms(&pools, next_n, slots, &row_ms);
            assert_eq!(tree.to_bits(), heap.to_bits(), "case {case}");
        }
    }

    /// vLLM's 512 MiB logits budget for GLM-5.3-Flash (index_topk 2048, one key per 4 tokens): (rows, keys, one request, gathered pools).
    #[test]
    fn prefill_indexer_chunks_follow_vllm() {
        let plan = PrefillIndexerPlan { index_topk: 2048, tokens_per_pool: 4, max_model_len: 1 << 20, max_logits_bytes: 512 << 20, scores_every_prefill: false };
        let chunks = |pairs: &[(u32, u32)]| indexer_chunks(&IterationBatch { prefill_chunk_pairs: pairs.to_vec(), ..Default::default() }, &plan)
            .iter().map(|chunk| (chunk.query_count, chunk.key_count, chunk.single_request, chunk.gathered_pools)).collect::<Vec<_>>();
        let rows = |pairs: &[(u32, u32)]| chunks(pairs).iter().map(|&(rows, _, single_request, _)| (rows, single_request)).collect::<Vec<_>>();
        // Every token fits the top-k: nothing to score.
        assert_eq!(chunks(&[(0, 2019)]), []);
        assert_eq!(chunks(&[(2000, 100)]), [(100, 525, true, 525)]);
        // One long context sends the short prompt through the indexer too; together they pass 2^27 logits.
        assert_eq!(chunks(&[(0, 1000), (261_120, 1048)]), [(1000, 250, true, 250), (1048, 65_542, true, 65_542)]);
        assert_eq!(chunks(&[(2048, 2048)]), [(2048, 1024, true, 1024)]);
        // 245760 pools leave 2^27 / 245760 = 546 rows a launch: the 31 logits + 31 top-k launches measured on B200. Keys gathered once.
        let sliced = chunks(&[(983_040 - 16_384, 16_384)]);
        assert_eq!(sliced.len(), 31);
        assert!(sliced[..30].iter().all(|chunk| chunk.0 == 546));
        assert_eq!((sliced[30].0, sliced[0].1, sliced[30].1), (4, 241_801, 245_760));
        assert_eq!(sliced[0].3, 245_760);
        assert!(sliced[1..].iter().all(|chunk| chunk.3 == 0));
        // Short requests share a launch, with row starts.
        assert_eq!(rows(&[(7000, 1000); 3]), [(3000, false)]);
        // A pack closes before the request that would overflow it. A request with no complete pool never launches alone.
        assert_eq!(rows(&[(118_000, 2000), (118_000, 2000), (0, 3)]), [(2000, true), (2003, false)]);
        let trailing = rows(&[(983_040 + 576, 16_384), (0, 3)]);
        assert_eq!(trailing.iter().map(|&(rows, _)| rows).sum::<u32>(), 16_384);
        assert!(trailing.iter().all(|&(_, single_request)| single_request));
    }

    /// A verify request's rows read its index keys once, over its complete pools.
    #[test]
    fn decode_rows_of_one_request_share_its_pools() {
        let batch = |contexts: [u32; 2], query_len| IterationBatch {
            decode_requests: contexts.map(|kv_len| DecodeRequest { kv_len, query_len, committed_rows: 1 }).to_vec(),
            ..Default::default()
        };
        let verify = batch([1000, 4001], 8);
        assert_eq!(verify.decode_row_count(), 16);
        assert_eq!(decode_shape(&verify, 4), (2, 1000));
        // (250 + 1000) / 2: the partial pool of 4001 is not scored.
        assert_eq!(mean_decode_pools(&verify, 4), 625);
        assert_eq!(decode_row_contexts(&batch([10, 50], 4)), [7, 8, 9, 10, 47, 48, 49, 50]);
    }

    /// The fork's auto chain: cooperative top-k up to 64 rows ahead of its own long-row kernels, on the GPUs it supports.
    #[test]
    fn cooperative_topk_only_precedes_an_auto_chain_kernel() {
        const COOPERATIVE: &[&str] = &["vllm_cuda_cooperative"];
        let cooperative_backends = |gpu_name: &str, long_row: &'static [&'static str], cooperative| {
            let bridge = PerfApiBridge::structure_only();
            let description = PersistentTopkDecodeOpDescription {
                config: DsaPersistentTopkDecodeKernelConfig {
                    backends: Vec::new(),
                    gpu_name: gpu_name.into(),
                    next_n: 1,
                    max_model_len: 8192.into(),
                    top_k: 512,
                    logits_row_stride: 8192.into(),
                    logits_dtype: DType::Fp32,
                    index_dtype: "int32".into(),
                    context_mode: "uniform_measured".into(),
                },
                tokens_per_pool: 4,
                index_topk: 2048,
                pricing: DecodeIndexerPricing::PerRequest { cooperative },
            };
            let defaults = BackendDefaults::new().kind::<DsaPersistentTopkDecodeSpec>(long_row);
            let built = description.build("topk".into(), "topk", &defaults, &bridge).unwrap();
            let mut builder = CostTreeBuilder::new();
            let root = built.compile(&mut builder);
            assert_eq!(builder.finish(root).n_slots(), 1);
            bridge.take_enum_report().into_iter().find(|leaf| leaf.name.ends_with(".cooperative")).map(|leaf| leaf.backends)
        };
        assert_eq!(cooperative_backends("NVIDIA B200", &["vllm_cuda"], Some(COOPERATIVE)).unwrap(), COOPERATIVE);
        assert!(cooperative_backends("NVIDIA B200", &["deep_select"], Some(COOPERATIVE)).is_some());
        assert!(cooperative_backends("NVIDIA B200", &["torch"], Some(COOPERATIVE)).is_none());
        assert!(cooperative_backends("A100-SXM4-80GB", &["vllm_cuda"], Some(COOPERATIVE)).is_none());
        assert!(cooperative_backends("NVIDIA B200", &["vllm_cuda"], None).is_none());
    }
}
