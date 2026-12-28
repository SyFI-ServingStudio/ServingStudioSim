//! Op signatures of DSA kpool sparse MLA attention (GLM-5.3).
//!
//! - `q_kv_rms_norm` → L1 `q_kv_rms_norm`; `batched_gemm` → L1 `batched_gemm` (MLA's q absorb / v up);
//! - `indexer_head_weights` → L1 `gemm_fp32_output` (fp32 input);
//! - `pooled_index_cache_update` → L1 `dsa_pooled_index_cache_update` (decode requests' pooled keys into the indexer cache);
//! - `paged_mqa_logits_decode` / `persistent_topk_decode` → the matching decode L1;
//! - `prefill_indexer` → two slots, `dsa_mqa_logits_prefill` + `dsa_topk_prefill` (one launch each per logits-budget chunk);
//! - `mla_cache_append` → L1 `mla_cache_append` (written before q absorb);
//! - `kpool_sparse_mla` → the composite L2 op `Glm53KpoolSparseMlaOp` (three slots: index remap, prefill, decode). Inside `dsl::when` with
//!   a false predicate its eval is not called: the three slots write zero, with Inputs derived here as in its private `derive_shape`;
//! - `indexer_weight_scale` / `gather_pools` / `write_pools` / `seed_pool_tail` / `expand_pools` / `index_key_layer_norm`: each has its own
//!   kernel in the engine but no L1 kind yet, so it is priced as an `elementwise` byte placeholder; operands and `math` give the real
//!   computation;
//! - other small launches without an L1 kind ([`launch`] and the functions built on it): listed one by one, priced by `elementwise` bytes,
//!   with `math` stating what each computes;
//! - `glue`: layout copies known only by the bytes they read and write; bytes per row are measured constants.
//!
//! The indexer's pool cache and tail ring and the MLA cache are request state (`dsl::request_state`), listed as operands of the ops that
//! read or write them. KV capacity comes from the deployment's cache layout, not from the shapes here.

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

/// The Sim's DType has no int32: index outputs (top-k indices, expanded pool indices) use Fp32 for its 4 bytes each. Not priced.
const INDEX_STANDIN_DTYPE: DType = DType::Fp32;

/// Key workspace of the prefill indexer: 40 keys per max_model_len, as in vLLM's `get_max_prefill_buffer_size`.
const PREFILL_KEY_WORKSPACE_PER_MODEL_LEN: u64 = 40;

// ───────────────────────── RMSNorm on q / kv ─────────────────────────

/// One launch normalizes both the "q" and "kv" parts of a packed tensor (vLLM's fused q/kv a norm). The output has the input's shape.
/// weights is [q norm weight, kv norm weight]; training passes None because its backward does not write their gradients yet.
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
    /// Affects only operand names.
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

// ───────────────────────── Per-head batched gemm ─────────────────────────

/// One gemm per head: input [rows, heads·k], weight [heads, n, k], output [rows, heads·n].
/// MLA's q absorb (k = qk_nope, n = latent) and v up (k = latent, n = v_head_dim) use different backends, told apart by call name in the
/// deployment's `BackendDefaults` (`.call("dsa.q_absorb", …)`).
pub fn batched_gemm(name: &str, input: Tensor, weight: Tensor) -> Tensor {
    record_batched_gemm(name, input, weight, None)
}

/// Like [`batched_gemm`], writing into an existing output (which may be a view of some rows: `dsl::view_with_rows`).
pub fn batched_gemm_into(name: &str, input: Tensor, weight: Tensor, output: Tensor) {
    record_batched_gemm(name, input, weight, Some(output));
}

fn record_batched_gemm(name: &str, input: Tensor, weight: Tensor, existing_output: Option<Tensor>) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let weight_info = dsl::tensor_info(weight);
    let [heads, output_columns, inner_dimension] = match weight_info.shape.as_slice() {
        [heads, output_columns, inner_dimension] => [heads.fixed().clone(), output_columns.fixed().clone(), inner_dimension.fixed().clone()],
        _ => panic!("{name}: {} should be [heads, n, k]", weight_info.name),
    };
    assert_eq!(input_info.last_fixed_dimension().get(), heads.get() * inner_dimension.get(), "{name}: width of {} should be heads·k", input_info.name);
    assert_eq!(input_info.dtype, weight_info.dtype, "{name}: the operands have different dtypes");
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

// ───────────────────────── Indexer head weights ─────────────────────────

/// The indexer's per-head weights: vLLM computes `weights_proj(hidden.float())` in fp32. The L1 is `gemm_fp32_output` with fp32 input; that
/// cast is a separate launch ([`cast_to_fp32`]) whose output is read here. The training model does not list the cast and passes the bf16
/// hidden directly. weight [index_heads, hidden], output [rows, index_heads] fp32.
pub fn indexer_head_weights(name: &str, hidden: Tensor, weight: Tensor) -> Tensor {
    let hidden_info = dsl::tensor_info(hidden);
    let weight_info = dsl::tensor_info(weight);
    let inner_dimension = hidden_info.last_fixed_dimension().clone();
    assert_eq!(weight_info.shape[1].fixed(), &inner_dimension, "{name}: inner dimensions do not match");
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

// ───────────────────────── Byte-placeholder glue ─────────────────────────

/// How many rows a glue launches with, and how many times. Iterations without rows do not launch it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RowwiseOpRowCount {
    /// All real tokens of the iteration.
    Tokens,
    /// New tokens of prefill requests (including chunked ones).
    PrefillTokens,
    /// rows rows of row_bytes bytes, repacked to priced_row_bytes per row (rounded up). elementwise rows are stored by total bytes, so
    /// measured rows fit.
    Repacked { rows: RowCountSource, row_bytes: u32, priced_row_bytes: u32 },
    /// Prefill tokens divided by this, rounded up: launches with very few bytes per row are priced several rows at a time.
    PrefillTokensDividedBy(u32),
    /// This fixed row count in iterations with prefill, whatever the batch size.
    FixedWithPrefill(u32),
    /// All prefill rows, only in iterations that skip the prefill indexer (everything is selected; the host writes causal indices
    /// directly).
    CausalPrefillTokens { index_topk: u32 },
    /// One launch per scoring pass of the prefill indexer, with that pass's rows.
    PrefillIndexerChunks(PrefillIndexerPlan),
    /// One launch per pack of requests the prefill indexer scores, with that pack's pools as rows.
    PrefillIndexerPacks(PrefillIndexerPlan),
    /// All rows of decode requests (more than the requests under verify).
    DecodeRows,
    /// Decode rows, only in iterations where the decode indexer runs (see [`decode_indexer_runs`]).
    IndexedDecodeRows { index_topk: u32 },
    /// Decode rows, only in iterations that skip the decode indexer (everything is selected; the host writes causal indices directly).
    CausalDecodeRows { index_topk: u32 },
}

impl RowwiseOpRowCount {
    /// Rows of each launch; empty when it does not launch. Repeats of an identical launch are in [`RowwiseOpCost::launch_count`].
    fn launches(self, batch: &IterationBatch) -> Vec<u32> {
        let when = |runs: bool, rows: u32| if runs { rows } else { 0 };
        let prefill_tokens = batch.prefill_token_count();
        let mut launches = match self {
            RowwiseOpRowCount::Tokens => vec![batch.resolve_row_count(RowCountSource::Tokens)],
            RowwiseOpRowCount::Repacked { rows, row_bytes, priced_row_bytes } => {
                let bytes = u64::from(batch.resolve_row_count(rows)) * u64::from(row_bytes);
                vec![u32::try_from(bytes.div_ceil(u64::from(priced_row_bytes))).expect("Repacked row count exceeds u32")]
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

/// Price of one glue: bytes read and written per row (measured constants), which rows it launches with, and how often.
#[derive(Clone, Copy, Debug)]
pub struct RowwiseOpCost {
    pub input_bytes_per_row: u32,
    pub output_bytes_per_row: u32,
    pub rows: RowwiseOpRowCount,
    /// How many times the same launch repeats: compiled as `Scale{launch_count}`.
    pub launch_count: u32,
    /// False when the deployment's kernel path does not launch it: the slot is still created and writes zero.
    pub kernel_runs: bool,
}

/// Byte-placeholder glue that makes a new tensor [rows of reads[0], output_width]. Writes zero in iterations without rows.
pub fn glue(name: &str, reads: &[Tensor], output_width: Dim, output_dtype: DType, cost: RowwiseOpCost) -> Tensor {
    let op_description = glue_op_description(cost, OperandNames::default());
    let output = NewOutput { name: format!("{name}.output"), shape: vec![reads[0].shape()[0].clone(), Extent::Fixed(output_width)], dtype: output_dtype };
    dsl::record_op(name, Box::new(op_description), reads.to_vec(), vec![output], vec![])[0]
}

/// LayerNorm on the indexer key (weight and bias are both [index_dim] fp32), priced by cost's bytes.
pub fn index_key_layer_norm(name: &str, key: Tensor, [weight, bias]: [Tensor; 2], cost: RowwiseOpCost) -> Tensor {
    let output = NewOutput { name: format!("{name}.output"), shape: key.shape(), dtype: key.dtype() };
    let math = OpMath::LayerNorm { eps: INDEX_KEY_LAYER_NORM_EPS, reduction: ReductionKernel::Persistent };
    let names = OperandNames { reads: &["key", "weight", "bias"], writes: &["output"] };
    dsl::record_op_with_math(name, Box::new(glue_op_description(cost, names)), math, vec![key, weight, bias], vec![output], vec![])[0]
}

/// Multiplies each head's weight by the query's quantization scale and the softmax scale (index_head_dim^-0.5 · index_heads^-0.5), priced
/// by cost's bytes. head_weights, query_scale and the output are all [rows, index_heads] fp32.
pub fn indexer_weight_scale(name: &str, head_weights: Tensor, query_scale: Tensor, indexer: &KpoolIndexer, cost: RowwiseOpCost) -> Tensor {
    dsl::expect_shape(name, query_scale, &head_weights.shape());
    let math = OpMath::IndexerWeightScale { scale: indexer.softmax_scale() };
    let names = OperandNames { reads: &["head_weights", "query_scale"], writes: &["output"] };
    let output = NewOutput { name: format!("{name}.output"), shape: head_weights.shape(), dtype: head_weights.dtype() };
    dsl::record_op_with_math(name, Box::new(glue_op_description(cost, names)), math, vec![head_weights, query_scale], vec![output], vec![])[0]
}

/// One launch without an L1 kind, priced by cost's bytes. math states what it computes. outputs are new tensors; in_place are written in
/// place (list them in reads too, unless this launch overwrites them entirely); names matches reads and outputs‖in_place position by
/// position. Returns the new tensors.
pub fn launch(name: &str, math: OpMath, names: OperandNames, reads: &[Tensor], outputs: Vec<NewOutput>, in_place: &[Tensor], cost: RowwiseOpCost) -> Vec<Tensor> {
    dsl::record_op_with_math(name, Box::new(glue_op_description(cost, names)), math, reads.to_vec(), outputs, in_place.to_vec())
}

/// Small launches that only prepare indices, masks or lengths for others: no IR tensors; formula says what they compute. Writes zero
/// without rows.
///
/// They are not wired as IR tensors because they read batch metadata (each row's position, each request's length), which the IR describes
/// through the batch; wiring their outputs would add operands to the kernels that read them. So the listing lacks their outputs (int32, 4
/// bytes per row) and their workspace stays unknown.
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

/// Shape and physical layout of the kpool indexer: its heads are replicated across TP ranks, not sharded.
#[derive(Clone, Debug)]
pub struct KpoolIndexer {
    pub index_heads: Dim,
    pub index_head_dim: Dim,
    pub index_topk: u32,
    /// Every tokens_per_pool tokens form one pool (index_kpool in the model config); top-k runs over pools (index_topk / tokens_per_pool).
    pub tokens_per_pool: u32,
    pub max_model_len: u32,
    pub cache_block_size: u32,
    /// The most bytes in one chunk of prefill logits (set by the deployment's kernel path).
    pub max_logits_bytes: u64,
    /// Rows per decode request in this iteration: 1 in plain decode, 1 + draft tokens under verify. Set by the deployment, in the kernel
    /// config.
    pub verify_width: u32,
    /// How a decode batch with unequal contexts is priced.
    pub decode_pricing: DecodeIndexerPricing,
    /// Scores whenever there is prefill, ignoring context lengths in the batch. For ShardQ's own batch, whose contexts are converted; the
    /// whole batch already decided whether to score.
    pub scores_every_prefill: bool,
}

/// How the indexer's logits and top-k are priced for a decode batch with unequal contexts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeIndexerPricing {
    /// Both kernels at the longest context, top-k on the grid with uniform random scores.
    LongestContext,
    /// Each kernel by how it spreads unequal requests: logits at the mean pool count; top-k has one CTA per row, priced at the longest row
    /// when one wave holds them all, otherwise by assigning rows in order to the first free SM. cooperative: the engine uses cooperative
    /// top-k (these are its candidate backends) for batches of at most 64 rows. It applies only when the long-row kernel is one on the
    /// engine's auto chain and the GPU supports it.
    PerRequest { cooperative: Option<&'static [&'static str]> },
}

/// What chunking the prefill indexer needs (vLLM's `_split_indexer_prefill_chunks`).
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

    /// Indices per row after selected pools are expanded: index_topk, plus up to tokens_per_pool − 1 from the incomplete pool.
    pub fn expanded_width(&self) -> u32 {
        self.index_topk + self.tokens_per_pool - 1
    }

    pub(super) fn selected_pool_count(&self) -> u32 {
        self.index_topk / self.tokens_per_pool
    }

    /// Source (vLLM 5629b2614): `self.softmax_scale` in `models/glm5next/common/attention.py`.
    pub(super) fn softmax_scale(&self) -> f64 {
        f64::from(self.index_head_dim.get()).powf(-0.5) * f64::from(self.index_heads.get()).powf(-0.5)
    }

    pub(super) fn pool_compression(&self) -> PoolCompressionMath {
        PoolCompressionMath { tokens_per_pool: self.tokens_per_pool, pools_per_page: self.cache_block_size, quant: INDEX_FP8_QUANT }
    }
}

/// The indexer's state per request, and the parameter used to compress a pool.
#[derive(Clone, Copy)]
pub struct IndexPools {
    /// [Requests, max_model_len / tokens_per_pool, index_dim + 4] fp8: per pool, one rotated and quantized key (part "key") and its scale
    /// (part "scale": 4 identical UE8M0 bytes, declared as fp8).
    pub pool_cache: Tensor,
    /// [Requests, 2, ring, index_dim] bf16: key (0) and gate_score (1) of the last ring tokens; token position p is at p % ring.
    pub tail_cache: Tensor,
    /// [tokens_per_pool, index_dim] fp32 parameter, added to gate_score.
    pub position_bias: Tensor,
}

impl IndexPools {
    /// prefix is the name prefix within the layer, e.g. `layers.3.dsa.indexer`.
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

/// For each prefill token, the (key, gate_score) pool ending at it, each [PrefillTokens, tokens_per_pool, index_dim]; priced by cost's
/// bytes.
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

/// Compresses each pool completed in prefill into one key, written in place into pool_cache; priced by cost's bytes.
pub fn write_pools(name: &str, (key_pools, gate_score_pools): (Tensor, Tensor), pools: &IndexPools, indexer: &KpoolIndexer, cost: RowwiseOpCost) {
    let names = OperandNames { reads: &["key_pools", "gate_score_pools", "position_bias", "pool_cache"], writes: &["pool_cache"] };
    dsl::record_op_with_math(name, Box::new(glue_op_description(cost, names)), OpMath::WritePools(indexer.pool_compression()),
        vec![key_pools, gate_score_pools, pools.position_bias, pools.pool_cache], vec![], vec![pools.pool_cache]);
}

/// Writes the key and gate_score of each prefill request's last tokens in place into tail_cache; priced by cost's bytes.
pub fn seed_pool_tail(name: &str, index_key: Tensor, gate_score: Tensor, pools: &IndexPools, indexer: &KpoolIndexer, cost: RowwiseOpCost) {
    let names = OperandNames { reads: &["key", "gate_score", "tail_cache"], writes: &["tail_cache"] };
    dsl::record_op_with_math(name, Box::new(glue_op_description(cost, names)), OpMath::SeedPoolTail { tokens_per_pool: indexer.tokens_per_pool },
        vec![index_key, gate_score, pools.tail_cache], vec![], vec![pools.tail_cache]);
}

/// Expands selected pools into token indices [rows of pools, index_topk + tokens_per_pool − 1] (int32, declared as fp32); priced by cost's
/// bytes. Decode rows and prefill rows launch separately (prefill first); rows says which this launch covers, and only those rows of the
/// output are filled.
pub fn expand_pools(name: &str, pools: Tensor, rows: RowGroup, indexer: &KpoolIndexer, cost: RowwiseOpCost) -> Tensor {
    let names = OperandNames { reads: &["pools"], writes: &["output"] };
    let math = OpMath::ExpandPools { tokens_per_pool: indexer.tokens_per_pool, rows };
    launch(name, math, names, &[pools], vec![index_output(name, pools, indexer.expanded_width())], &[], cost)[0]
}

/// Converts selected pool ids to int64 for [`expand_pools`]. The Sim's DType has no integers, so fp32 stands in: an int64 takes two
/// columns.
pub fn pool_ids_to_int64(name: &str, pools: Tensor, rows: RowGroup, indexer: &KpoolIndexer, cost: RowwiseOpCost) -> Tensor {
    let names = OperandNames { reads: &["input"], writes: &["output"] };
    launch(name, OpMath::ToInt64 { rows }, names, &[pools], vec![index_output(name, pools, 2 * indexer.selected_pool_count())], &[], cost)[0]
}

/// An index tensor with as many rows as rows_like.
fn index_output(name: &str, rows_like: Tensor, width: u32) -> NewOutput {
    NewOutput { name: format!("{name}.output"), shape: vec![rows_like.shape()[0].clone(), Extent::Fixed(Dim::lit(width))], dtype: INDEX_STANDIN_DTYPE }
}

/// The index buffer sparse attention reads, [Tokens, width] (int32, declared as fp32): token positions within the request, −1 for empty.
/// [`clear_token_indices`] fills it with −1, then [`write_token_indices`] or [`write_causal_indices`] writes the rows.
pub fn token_indices(name: &str, width: u32) -> Tensor {
    dsl::uninitialized_activation(name, vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(Dim::lit(width))], INDEX_STANDIN_DTYPE, false)
}

pub fn clear_token_indices(name: &str, buffer: Tensor, cost: RowwiseOpCost) {
    launch(name, OpMath::ClearTokenIndices { value: -1 }, OperandNames { reads: &[], writes: &["token_indices"] }, &[], vec![], &[buffer], cost);
}

/// Copies expanded indices into the first columns of these rows in the buffer.
pub fn write_token_indices(name: &str, expanded: Tensor, buffer: Tensor, rows: RowGroup, cost: RowwiseOpCost) {
    let names = OperandNames { reads: &["indices", "token_indices"], writes: &["token_indices"] };
    launch(name, OpMath::WriteTokenIndices { rows }, names, &[expanded, buffer], vec![], &[buffer], cost);
}

/// Without scoring: these rows see themselves and every earlier token.
pub fn write_causal_indices(name: &str, buffer: Tensor, rows: RowGroup, cost: RowwiseOpCost) {
    let names = OperandNames { reads: &["token_indices"], writes: &["token_indices"] };
    launch(name, OpMath::WriteCausalIndices { rows }, names, &[buffer], vec![], &[buffer], cost);
}

/// Before scoring, copies the prefill requests' pool keys and scales from scattered pages into one contiguous tensor (shaped like
/// pool_cache; only each request's first pools are filled). Priced by cost's bytes.
pub fn gather_pool_keys(name: &str, pools: &IndexPools, indexer: &KpoolIndexer, cost: RowwiseOpCost) -> Tensor {
    let names = OperandNames { reads: &["pool_cache"], writes: &["pool_keys"] };
    // pool_cache counts the requests of the batch that declared it; the copy holds only the current batch's requests.
    let mut shape = pools.pool_cache.shape();
    shape[0] = Extent::BatchRows(shape[0].row_count_source());
    let output = NewOutput { name: format!("{name}.pool_keys"), shape, dtype: pools.pool_cache.dtype() };
    launch(name, OpMath::GatherPoolKeys { tokens_per_pool: indexer.tokens_per_pool }, names, &[pools.pool_cache], vec![output], &[], cost)[0]
}

/// Casts hidden to fp32 (read by the indexer's head_weights); priced by cost's bytes.
pub fn cast_to_fp32(name: &str, input: Tensor, cost: RowwiseOpCost) -> Tensor {
    let output = NewOutput { name: format!("{name}.output"), shape: input.shape(), dtype: DType::Fp32 };
    launch(name, OpMath::ToFp32, OperandNames { reads: &["input"], writes: &["output"] }, &[input], vec![output], &[], cost)[0]
}

/// Writes each decode request's keys of this step into its tail ring and compresses completed pools into the fp8 indexer cache, both in
/// place. `verify_width` tokens per request; the tail ring is priced as exactly one pool long. Writes zero without decode.
pub fn pooled_index_cache_update(name: &str, index_key: Tensor, gate_score: Tensor, pools: &IndexPools, indexer: &KpoolIndexer) {
    let key_info = dsl::tensor_info(index_key);
    assert_eq!(key_info.last_fixed_dimension(), &indexer.index_head_dim, "{name}: width of {} should be index_head_dim", key_info.name);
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

/// Pool logits for decode requests: priced at the longest context's pool count. Writes zero without decode. query is the fp8-quantized
/// indexer query, weights the per-head fp32 weights, pool keys come from pool_cache. One row per decode request; output logits [Tokens,
/// max_model_len / tokens_per_pool].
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
    // One column per pool; the config's max_model_len is a key of the L1 profile and stays as measured.
    let pools = max_model_len / Dim::param("index_kpool", indexer.tokens_per_pool);
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(pools)], dtype: DType::Fp32 };
    let math = OpMath::PoolLogits { tokens_per_pool: indexer.tokens_per_pool };
    dsl::record_op_with_math(name, Box::new(op_description), math, vec![query, weights, pool_cache], vec![output], vec![])[0]
}

/// Whether decode logits and top-k run in this iteration. When no request in the whole batch (prefill included) exceeds index_topk tokens,
/// everything is selected and the host writes the indices directly. That branch is on the host, so replaying a full CUDA graph still runs
/// the captured long path.
fn decode_indexer_runs(batch: &IterationBatch, index_topk: u32) -> bool {
    batch.longest_decode_context()
        .is_some_and(|longest| batch.replays_full_graph || longest > index_topk || prefill_indexer_rows(batch, index_topk) > 0)
}

/// Pools scored for a decode request: only complete ones (vLLM's indexer metadata does `seq_lens //= compress_ratio`), at least 1 so the
/// kernel has a shape.
pub(super) fn decode_pool_count(context: u32, tokens_per_pool: u32) -> u32 {
    (context / tokens_per_pool).max(u32::from(context > 0))
}

/// Total pools over requests, rounded up: the equal-length batch with the same total.
fn mean_decode_pools(batch: &IterationBatch, tokens_per_pool: u32) -> u32 {
    let total: u64 = batch.decode_requests.iter().map(|request| u64::from(decode_pool_count(request.kv_len, tokens_per_pool))).sum();
    total.div_ceil(u64::from(batch.decode_request_count().max(1))) as u32
}

/// Decode kernels are priced at (decode requests, pools of the longest context).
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

/// Pool top-k for decode requests (index_topk / tokens_per_pool pools), priced as [`DecodeIndexerPricing`] says. Writes zero without
/// decode. Outputs pool indices.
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
        // The engine's auto chain: cooperative up to 64 rows, the long-row kernel beyond. Decided on the backends after overrides; GPUs
        // before SM90 and SM12x do not take it.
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
    /// Used for at most `COOPERATIVE_MAX_ROWS` rows; its time goes into the same slot.
    cooperative_kernel: Option<DsaPersistentTopkDecodeKernel>,
    /// Rows that run at once (the GPU's SM count). None: the whole batch is priced as one wave.
    parallel_rows: Option<u32>,
    /// Cache of per-row times, indexed by pool count (NaN: not computed yet); they depend only on the kernel and the pool count. Only
    /// values inside the measured grid are stored, so an off-grid one is looked up, and flagged, every time. A `Mutex` only because a built
    /// model must be `Sync`.
    row_time_ms: Mutex<Vec<f64>>,
    tokens_per_pool: u32,
    index_topk: u32,
}

impl BuiltPersistentTopkDecodeOp {
    /// For more rows than one wave (parallel_rows): a launch's fixed time + the finish time of assigning rows in order to the first free
    /// SM.
    fn many_waves(&self, batch: &IterationBatch, parallel_rows: u32) -> LeafMetrics {
        let verify_width = self.kernel.config.next_n;
        let input = |batch_size, context_len| DsaPersistentTopkDecodeKernelInput { batch_size, context_len };
        // Per-row time comes from a wave filled with TOPK_WAVE_ROWS rows.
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
        // flops and bytes follow the total pool count; energy scales with time.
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
        // The config's next_n is rows per request; the launched rows follow from it.
        let rows = batch_size * self.kernel.config.next_n;
        let metrics = if !active || !decode_indexer_runs(batch, self.index_topk) {
            LeafMetrics::ZERO
        } else if let Some(cooperative_kernel) = self.cooperative_kernel.as_ref().filter(|_| rows <= COOPERATIVE_MAX_ROWS) {
            // The chosen backend is not in this slot's candidate list.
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

/// The prefill indexer: runs only when some prefill request's context exceeds index_topk. Prefill rows are chunked by the logits budget;
/// each chunk launches logits once and top-k once, each summed into its slot (`{name}.mqa_logits_prefill`, `{name}.topk_prefill`). When a
/// chunk packs several requests, top-k can use only backends that take row starts. Outputs pool indices.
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
        // Chunks that pack several requests need a backend that takes row starts; no separate kernel is needed when every candidate does.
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
    /// Top-k for chunks that pack several requests: only the candidate backends that take row starts. None when every candidate does.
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
            // Both slots write zero; the Input is this iteration's chunks, planned only when Inputs are recorded (no timing).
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
                    // Packed chunks use the packed kernel; map its backend index back to the full candidate list.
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

/// The prefill indexer's chunks in this iteration; empty when the indexer does not run.
fn indexer_chunks(batch: &IterationBatch, plan: &PrefillIndexerPlan) -> Vec<IndexerChunk> {
    if plan.scores_every_prefill || prefill_indexer_rows(batch, plan.index_topk) > 0 {
        plan_indexer_chunks(&batch.prefill_chunk_pairs, plan)
    } else {
        Vec::new()
    }
}

/// Rows the prefill indexer runs: all prefill tokens when some prefill request's context exceeds index_topk, otherwise 0.
fn prefill_indexer_rows(batch: &IterationBatch, index_topk: u32) -> u32 {
    let needed = batch.prefill_chunk_pairs.iter().any(|&(prefix_tokens, appended_tokens)| prefix_tokens + appended_tokens > index_topk);
    if needed { batch.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).sum() } else { 0 }
}

/// One prefill indexer launch: query rows, the key count it is priced at, and whether it holds a single request.
#[derive(Clone, Copy, Debug)]
struct IndexerChunk {
    query_count: u32,
    key_count: u32,
    single_request: bool,
    /// Pools copied into one contiguous tensor before scoring: a pack copies once, on its first slice; later slices reuse it and have 0.
    gathered_pools: u32,
}

/// Packs requests by the key workspace and the logits budget, then slices each pack's rows by the budget (vLLM's
/// `_split_indexer_prefill_chunks`).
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

/// One slice: rows [offset, offset + slice_query_count). The key count is that of the pooled causal triangle with as many (row, pool) pairs
/// (the i-th row from the end sees ceil(i / tokens_per_pool) fewer pools); for one request ending on a pool boundary it is that request's
/// pool count.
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
    // A triangle holds only so many rows; several new requests packed into one chunk can reach that limit.
    let least_key_count = (slice_query_count / u64::from(tokens_per_pool)).max(1);
    IndexerChunk {
        query_count: u32::try_from(slice_query_count).expect("prefill indexer query_count overflow u32"),
        key_count: u32::try_from(key_count.max(least_key_count)).expect("prefill indexer key_count overflow u32"),
        single_request: packed_requests.len() == 1,
        gathered_pools: 0,
    }
}

/// Total pools visible to the queries at positions 0..count.
fn pool_prefix_sum(count: u32, kpool: u32) -> u64 {
    let (count, kpool) = (u64::from(count), u64::from(kpool));
    let (whole_pools, remainder) = (count / kpool, count % kpool);
    kpool * whole_pools * whole_pools.saturating_sub(1) / 2 + whole_pools * (remainder + 1)
}

// ───────────────────────── kpool sparse MLA ─────────────────────────

/// Shape and physical layout of the sparse MLA (the strings are vLLM GLM-5.3's cache / page table conventions).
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
    /// Latent KV is divided by this when converted to cache_dtype. Only in `math`.
    pub cache_scale: f64,
    pub cache_block_size: u32,
    pub max_model_len: u32,
    /// A fused kernel outside this op builds the page table for decode rows, so index remap covers only prefill rows.
    pub decode_remap_elsewhere: bool,
    /// query holds only the prefill rows ShardQ gave this rank (ascending row order, all heads). Only in `math`.
    pub query_is_shard: bool,
}

/// Latent KV of every request: [Requests, max_model_len, latent].
pub fn mla_cache(name: &str, attention: &KpoolSparseMla) -> Tensor {
    let shape = vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(Dim::param("max_model_len", attention.max_model_len)), Extent::Fixed(attention.latent_dim.clone())];
    dsl::request_state(name, shape, attention.cache_dtype)
}

/// Writes the latent KV of rows ([`RowCountSource::Tokens`], or [`RowCountSource::PrefillTokens`] when a fused kernel already wrote the
/// decode rows) in place into cache ([`mla_cache`]). The engine writes it before q absorb.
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

/// Sparse attention over the tokens the indexer selected, reading both k and v from cache (written first by [`mla_cache_append`]). For
/// token_indices see [`token_indices`]; when another kernel built the decode rows' page table ([`KpoolSparseMla::decode_remap_elsewhere`]),
/// pass decode_page_table too. query is fp8 [rows, heads·latent]; the output has its shape in output_dtype. When query has only decode rows
/// ([`RowCountSource::DecodeRequests`]), only those are computed even in a mixed batch.
pub fn kpool_sparse_mla(name: &str, query: Tensor, token_indices: Tensor, decode_page_table: Option<Tensor>, cache: Tensor, output_dtype: DType, attention: &KpoolSparseMla) -> Tensor {
    assert_eq!(decode_page_table.is_some(), attention.decode_remap_elsewhere, "{name}: decode_page_table and decode_remap_elsewhere disagree");
    let query_info = dsl::tensor_info(query);
    assert_eq!(query_info.last_fixed_dimension().get(), attention.heads.get() * attention.latent_dim.get(), "{name}: query width should be heads·latent");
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
        // Look up each of the two inner kernels. Compute dtypes follow how Glm53KpoolSparseMlaOp builds its configs: sparse attention uses
        // q_dtype, index remap has none.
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
    // The rest is used only to build Inputs when the predicate is false; values as in Glm53KpoolSparseMlaOp's build.
    index_topk: u32,
    index_kpool: u32,
    selected_k: u32,
    /// The most rows per prefill launch (when the backend has a limit).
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
            // The three slots write zero; Inputs are derived once, when first asked for (only when recording), and shared by the three.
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
    /// In iterations with prefill, decode rows launch together with the prefill rows (slot 1); there is no separate decode launch.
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

/// The context each decode row sees: a request's rows are its last query_len positions.
fn decode_row_contexts(batch: &IterationBatch) -> Vec<u32> {
    batch.decode_requests.iter().flat_map(|request| request.kv_len + 1 - request.query_len..=request.kv_len).collect()
}

/// Inputs of kpool sparse MLA's three slots (recorded when the predicate is false).
struct KpoolSparseMlaSlotInputs {
    index_remap: DsaSparseIndexRemapKernelInput,
    prefill: DsaSparseMlaPrefillLog,
    decode: DsaSparseMlaDecodeLog,
}

impl BuiltKpoolSparseMlaOp {
    /// (query rows, context length) of each prefill request; empty when only decode rows are computed.
    fn prefill_query_cache_pairs(&self, batch: &IterationBatch) -> Vec<(u32, u32)> {
        if self.decode_rows_only {
            return Vec::new();
        }
        batch.prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| (appended_tokens, prefix_tokens + appended_tokens)).collect()
    }

    /// Derives the three slots' Inputs by the rules of `derive_shape` in `compound/glm53_kpool_sparse_mla.rs`, without timing. Row order as
    /// in vLLM: decode rows, then prefill rows. Prefill rows fill launches in turn up to the launch limit, each launch merged into one
    /// (rows, equivalent cache length) cell; iterations with prefill have no separate decode launch.
    fn inactive_slot_inputs(&self, prefill_query_cache_pairs: &[(u32, u32)], decode_context_lens: &[u32]) -> KpoolSparseMlaSlotInputs {
        let (index_topk, index_kpool) = (self.index_topk, self.index_kpool);
        let max_rows_per_launch = self.max_prefill_rows_per_launch.map_or(u64::MAX, u64::from);
        let (mut row_count, mut decode_valid_count): (u64, u64) = (0, 0);
        let mut total_valid_count: u64 = 0;
        // (rows, valid slots) of the launch being filled, and the launches already full (or finished).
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
            // This request's rows see causal lengths first..=context; split where a launch fills up.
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

// The next four functions match the private functions of the same names in `compound/glm53_kpool_sparse_mla.rs`.

/// Merges a launch's query_count rows into one `CausalTail` query: picks the cache length whose causal tail has a slot count closest to
/// target_slot_count. Slots grow monotonically with cache length (from Q(Q+1)/2 to Q·cap), hence the binary search.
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

/// Total slots of a causal tail of query_count rows ending at cache_token_count, at most cap slots per row (as `CausalTail` reads them).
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

/// Slots read under the kpool rule by a row at causal position span (counted from 1).
fn pooled_valid_count(span: u32, index_topk: u32, index_kpool: u32) -> u32 {
    span.min(index_topk + span % index_kpool)
}

/// Sum of [`pooled_valid_count`] over first..=last: closed form for span ≤ index_topk and for span ≥ index_topk + index_kpool; the fewer
/// than index_kpool spans between are added one by one.
fn pooled_valid_total(first: u32, last: u32, index_topk: u32, index_kpool: u32) -> u64 {
    let (first, last) = (u64::from(first), u64::from(last));
    let (topk, kpool) = (u64::from(index_topk), u64::from(index_kpool));
    // Sum of span % kpool over the spans below count.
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
