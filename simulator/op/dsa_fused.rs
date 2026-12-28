//! Fused kernels for the front of kpool DSA, each replacing several of the engine's launches with one. Each can be priced only by the
//! backend the deployment names: another backend in the preset would be another kernel, so the build fails.
//!
//! For the launches without fusion see [`dsa`](crate::dsa).

use kernel::bridge::{DType, KernelKind};
use kernel::kernels::{
    BatchedGemmStaticFp8QuantKernel, BatchedGemmStaticFp8QuantKernelConfig, BatchedGemmStaticFp8QuantKernelInput,
    BatchedGemmStaticFp8QuantSpec, DsaFp32SplitStateUpdateKernel, DsaFp32SplitStateUpdateKernelConfig, DsaFp32SplitStateUpdateKernelInput,
    DsaFp32SplitStateUpdateSpec, DsaPooledTopkPageTableKernel, DsaPooledTopkPageTableKernelConfig, DsaPooledTopkPageTableKernelInput,
    DsaPooledTopkPageTableSpec, Fp32RowSplitLayerNormKernel, Fp32RowSplitLayerNormKernelConfig, Fp32RowSplitLayerNormKernelInput,
    Fp32RowSplitLayerNormSpec, HadamardFp8QuantWeightScaleKernel, HadamardFp8QuantWeightScaleKernelConfig,
    HadamardFp8QuantWeightScaleKernelInput, HadamardFp8QuantWeightScaleSpec,
};
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use language::math::{OpMath, INDEX_FP8_QUANT, INDEX_KEY_LAYER_NORM_EPS};
use crate::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};
use crate::dsa::{decode_pool_count, IndexPools, KpoolIndexer};

fn check_pinned_backend(built: &[&'static str], pinned: &[&'static str], kind: KernelKind, role: &str) -> Result<(), BuildError> {
    if built == pinned {
        return Ok(());
    }
    Err(BuildError::NoBackendForLaunch { kind, role: role.to_string(), backends: built.to_vec(), launch: "a fused DSA launch, which only its configured backend prices" })
}

/// Columns of one fused-projection row (fp32): the q and latent kv down-projections, indexer key, pooling gate score, indexer head weights.
#[derive(Clone, Debug)]
pub struct SplitRowColumns {
    pub q_lora: Dim,
    pub kv_lora: Dim,
    pub index_dim: Dim,
    pub index_heads: Dim,
}

/// The parts of the fused projection after the split.
#[derive(Clone, Copy)]
pub struct SplitRows {
    /// [rows, q_lora + kv_lora] bf16, with parts "q" and "kv".
    pub latents: Tensor,
    pub index_key: Tensor,
    pub gate_score: Tensor,
    /// [rows, index_heads] fp32.
    pub head_weights: Tensor,
}

fn split_outputs(name: &str, packed: Tensor, columns: &SplitRowColumns) -> Vec<NewOutput> {
    let packed_info = dsl::tensor_info(packed);
    let width = columns.q_lora.get() + columns.kv_lora.get() + 2 * columns.index_dim.get() + columns.index_heads.get();
    assert_eq!(packed_info.last_fixed_dimension().get(), width, "{name}: width of {} is not the sum of the columns", packed_info.name);
    assert_eq!(packed_info.dtype, DType::Fp32, "{name}: the fused projection should be fp32");
    let output = |suffix: &str, width: Dim, dtype: DType| NewOutput { name: format!("{name}.{suffix}"), shape: vec![packed_info.shape[0].clone(), Extent::Fixed(width)], dtype };
    vec![
        output("latents", columns.q_lora.clone() + columns.kv_lora.clone(), DType::Bf16),
        output("index_key", columns.index_dim.clone(), DType::Bf16),
        output("gate_score", columns.index_dim.clone(), DType::Bf16),
        output("head_weights", columns.index_heads.clone(), DType::Fp32),
    ]
}

fn split_rows(outputs: Vec<Tensor>, columns: &SplitRowColumns) -> SplitRows {
    let [latents, index_key, gate_score, head_weights] = outputs[..] else { unreachable!("four outputs") };
    dsl::define_parts(latents, &[("q", columns.q_lora.clone()), ("kv", columns.kv_lora.clone())]);
    SplitRows { latents, index_key, gate_score, head_weights }
}

/// Splits the fused projection's prefill rows into bf16 parts and applies LayerNorm to the indexer key (index_key_norm is its [weight,
/// bias]) → L1 `fp32_row_split_layer_norm`. Prefill rows only: writes zero without prefill. latents have not had their RMSNorm yet.
pub fn fp32_row_split_layer_norm(name: &str, packed: Tensor, index_key_norm: [Tensor; 2], columns: &SplitRowColumns) -> SplitRows {
    let op_description = Fp32RowSplitLayerNormOpDescription {
        config: Fp32RowSplitLayerNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            bf16_lead_cols: columns.q_lora.clone() + columns.kv_lora.clone(),
            norm_cols: columns.index_dim.clone(),
            bf16_trail_cols: columns.index_dim.clone(),
            fp32_tail_cols: columns.index_heads.clone(),
        },
    };
    let math = OpMath::SplitHiddenRows { latent_norm_eps: None, index_key_norm_eps: INDEX_KEY_LAYER_NORM_EPS, pool_update: None };
    let reads = [packed].into_iter().chain(index_key_norm).collect();
    split_rows(dsl::record_op_with_math(name, Box::new(op_description), math, reads, split_outputs(name, packed, columns), vec![]), columns)
}

struct Fp32RowSplitLayerNormOpDescription {
    config: Fp32RowSplitLayerNormKernelConfig,
}

impl OpDescription for Fp32RowSplitLayerNormOpDescription {
    fn fold_key(&self) -> String {
        format!("fp32_row_split_layer_norm {:?}", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<Fp32RowSplitLayerNormSpec>(call_name, config.compute_dtype())?;
        let pinned = config.backends.clone();
        let kernel = Fp32RowSplitLayerNormKernel::build(name.clone(), config, bridge)?;
        check_pinned_backend(&kernel.config.backends, &pinned, kernel.kind(), &name)?;
        Ok(Box::new(BuiltFp32RowSplitLayerNormOp { name, kernel }))
    }
}

struct BuiltFp32RowSplitLayerNormOp {
    name: String,
    kernel: Fp32RowSplitLayerNormKernel,
}

impl BuiltOp for BuiltFp32RowSplitLayerNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_tokens = batch.prefill_token_count();
        eval_atomic_op(&self.kernel, Fp32RowSplitLayerNormKernelInput { num_tokens }, active && self.launches_slot(batch, 0), evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        batch.prefill_token_count() > 0
    }
}

/// Writes all state for the fused projection's decode rows at once → L1 `dsa_fp32_split_state_update`: the split into bf16 parts, LayerNorm
/// on the indexer key, RMSNorm on q / kv, latent kv into the MLA cache, pooled keys into the indexer cache. `indexer.verify_width` rows per
/// decode request; writes zero without decode. prefill_rows are the finished prefill rows (latents normalized), merged unchanged into the
/// returned whole-batch parts. latent_norms is the [q, kv] norm weights, index_key_norm is [weight, bias]. mla_cache and both caches in
/// pools are written in place.
#[allow(clippy::too_many_arguments)]
pub fn fp32_split_state_update(name: &str, packed: Tensor, prefill_rows: &SplitRows, latent_norms: [Tensor; 2], latent_norm_eps: f64, index_key_norm: [Tensor; 2],
    columns: &SplitRowColumns, mla_cache: Tensor, pools: &IndexPools, indexer: &KpoolIndexer) -> SplitRows {
    let op_description = Fp32SplitStateUpdateOpDescription {
        config: DsaFp32SplitStateUpdateKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            next_n: indexer.verify_width,
            q_lora_cols: columns.q_lora.clone(),
            kv_lora_cols: columns.kv_lora.clone(),
            index_dim: columns.index_dim.clone(),
            fp32_tail_cols: columns.index_heads.clone(),
            pool_size: indexer.tokens_per_pool,
            tail_ring: indexer.tokens_per_pool,
            block_size: indexer.cache_block_size,
        },
    };
    let math = OpMath::SplitHiddenRows { latent_norm_eps: Some(latent_norm_eps), index_key_norm_eps: INDEX_KEY_LAYER_NORM_EPS, pool_update: Some(indexer.pool_compression()) };
    let states = [mla_cache, pools.tail_cache, pools.pool_cache];
    let reads = [packed, prefill_rows.latents, prefill_rows.index_key, prefill_rows.gate_score, prefill_rows.head_weights].into_iter()
        .chain(latent_norms).chain(index_key_norm).chain([pools.position_bias]).chain(states).collect();
    split_rows(dsl::record_op_with_math(name, Box::new(op_description), math, reads, split_outputs(name, packed, columns), states.to_vec()), columns)
}

struct Fp32SplitStateUpdateOpDescription {
    config: DsaFp32SplitStateUpdateKernelConfig,
}

impl OpDescription for Fp32SplitStateUpdateOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_fp32_split_state_update {:?}", self.config)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames {
            reads: &["packed", "prefill_latents", "prefill_index_key", "prefill_gate_score", "prefill_head_weights", "q_norm", "kv_norm", "index_key_norm_weight",
                "index_key_norm_bias", "position_bias", "mla_cache", "tail_cache", "pool_cache"],
            writes: &["latents", "index_key", "gate_score", "head_weights", "mla_cache", "tail_cache", "pool_cache"],
        }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaFp32SplitStateUpdateSpec>(call_name, config.compute_dtype())?;
        let pinned = config.backends.clone();
        let kernel = DsaFp32SplitStateUpdateKernel::build(name.clone(), config, bridge)?;
        check_pinned_backend(&kernel.config.backends, &pinned, kernel.kind(), &name)?;
        Ok(Box::new(BuiltFp32SplitStateUpdateOp { name, kernel }))
    }
}

struct BuiltFp32SplitStateUpdateOp {
    name: String,
    kernel: DsaFp32SplitStateUpdateKernel,
}

impl BuiltOp for BuiltFp32SplitStateUpdateOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_requests = batch.decode_request_count();
        eval_atomic_op(&self.kernel, DsaFp32SplitStateUpdateKernelInput { num_requests }, active && self.launches_slot(batch, 0), evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        !batch.decode_requests.is_empty()
    }
}

/// Reads the indexer query in place from the concatenated projection [rows, lead + heads·head_dim] (part "index_query"; the columns before
/// it are skipped), applies the Hadamard rotation and per-head FP8 quantization, and multiplies each head's weight by the scale → L1
/// `hadamard_fp8_quant_weight_scale`. Returns (quantized query, scaled weights fp32).
pub fn hadamard_fp8_quant_weight_scale(name: &str, packed: Tensor, head_weights: Tensor, indexer: &KpoolIndexer) -> (Tensor, Tensor) {
    let index_head_dim = indexer.index_head_dim.clone();
    let packed_info = dsl::tensor_info(packed);
    let index_heads = head_weights.last_dim();
    let query_width = packed_info.part_width("index_query").clone();
    assert_eq!(query_width.get(), index_heads.get() * index_head_dim.get(), "{name}: indexer query width should be heads·head_dim");
    let op_description = HadamardFp8QuantWeightScaleOpDescription {
        config: HadamardFp8QuantWeightScaleKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: index_heads,
            head_dim: index_head_dim,
            lead_cols: packed_info.last_fixed_dimension().clone() - query_width.get(),
            input_dtype: packed_info.dtype,
        },
        row_count_source: packed_info.row_count_source(),
    };
    let quantized = NewOutput { name: format!("{name}.output"), shape: vec![packed_info.shape[0].clone(), Extent::Fixed(query_width)], dtype: DType::Fp8E4m3 };
    let scaled_weights = NewOutput { name: format!("{name}.weights"), shape: head_weights.shape(), dtype: DType::Fp32 };
    let math = OpMath::HadamardFp8Quant { quant: INDEX_FP8_QUANT, weight_scale: Some(indexer.softmax_scale()) };
    let outputs = dsl::record_op_with_math(name, Box::new(op_description), math, vec![packed, head_weights], vec![quantized, scaled_weights], vec![]);
    (outputs[0], outputs[1])
}

struct HadamardFp8QuantWeightScaleOpDescription {
    config: HadamardFp8QuantWeightScaleKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for HadamardFp8QuantWeightScaleOpDescription {
    fn fold_key(&self) -> String {
        format!("hadamard_fp8_quant_weight_scale {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<HadamardFp8QuantWeightScaleSpec>(call_name, config.compute_dtype())?;
        let pinned = config.backends.clone();
        let kernel = HadamardFp8QuantWeightScaleKernel::build(name.clone(), config, bridge)?;
        check_pinned_backend(&kernel.config.backends, &pinned, kernel.kind(), &name)?;
        Ok(Box::new(BuiltHadamardFp8QuantWeightScaleOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltHadamardFp8QuantWeightScaleOp {
    name: String,
    kernel: HadamardFp8QuantWeightScaleKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltHadamardFp8QuantWeightScaleOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, HadamardFp8QuantWeightScaleKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// Per-head batched gemm whose epilogue quantizes the output to FP8 with a static scale → L1 `batched_gemm_static_fp8_quant`.
/// input [rows, heads·k], weight [heads, n, k], output [rows, heads·n] fp8. scale appears only in `math`.
pub fn batched_gemm_static_fp8_quant(name: &str, input: Tensor, weight: Tensor, scale: f64) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let weight_shape = weight.shape();
    let [heads, output_columns, inner_dimension] = [0, 1, 2].map(|axis| weight_shape[axis].fixed().clone());
    assert_eq!(input_info.last_fixed_dimension().get(), heads.get() * inner_dimension.get(), "{name}: width of {} should be heads·k", input_info.name);
    let op_description = BatchedGemmStaticFp8QuantOpDescription {
        config: BatchedGemmStaticFp8QuantKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_batches: heads.clone(),
            n: output_columns.clone(),
            k: inner_dimension,
            dtype: weight.dtype(),
        },
        row_count_source: input_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![input_info.shape[0].clone(), Extent::Fixed(heads * output_columns)], dtype: DType::Fp8E4m3 };
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::StaticFp8Quant { scale: Some(scale) }, vec![input, weight], vec![output], vec![])[0]
}

struct BatchedGemmStaticFp8QuantOpDescription {
    config: BatchedGemmStaticFp8QuantKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for BatchedGemmStaticFp8QuantOpDescription {
    fn fold_key(&self) -> String {
        format!("batched_gemm_static_fp8_quant {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<BatchedGemmStaticFp8QuantSpec>(call_name, config.compute_dtype())?;
        let pinned = config.backends.clone();
        let kernel = BatchedGemmStaticFp8QuantKernel::build(name.clone(), config, bridge)?;
        check_pinned_backend(&kernel.config.backends, &pinned, kernel.kind(), &name)?;
        Ok(Box::new(BuiltBatchedGemmStaticFp8QuantOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltBatchedGemmStaticFp8QuantOp {
    name: String,
    kernel: BatchedGemmStaticFp8QuantKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltBatchedGemmStaticFp8QuantOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, BatchedGemmStaticFp8QuantKernelInput { m: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// Writes the pools selected for decode rows straight into the final physical page table and valid counts → L1
/// `dsa_pooled_topk_page_table`, priced at the longest context's pool count. Writes zero without decode. Returns indices [rows,
/// page_table_width] (int32, declared as fp32).
pub fn pooled_topk_page_table(name: &str, selected_pools: Tensor, indexer: &KpoolIndexer, page_table_width: u32) -> Tensor {
    let op_description = PooledTopkPageTableOpDescription {
        config: DsaPooledTopkPageTableKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            next_n: indexer.verify_width,
            max_model_len: Dim::param("max_model_len", indexer.max_model_len),
            top_k: indexer.selected_pool_count(),
            kpool: indexer.tokens_per_pool,
            page_table_width,
            block_size: indexer.cache_block_size,
            index_dtype: "int32".into(),
        },
        tokens_per_pool: indexer.tokens_per_pool,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![selected_pools.shape()[0].clone(), Extent::Fixed(Dim::lit(page_table_width))], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(op_description), vec![selected_pools], vec![output], vec![])[0]
}

struct PooledTopkPageTableOpDescription {
    config: DsaPooledTopkPageTableKernelConfig,
    tokens_per_pool: u32,
}

impl OpDescription for PooledTopkPageTableOpDescription {
    fn fold_key(&self) -> String {
        format!("dsa_pooled_topk_page_table {:?} tokens_per_pool={:?}", self.config, self.tokens_per_pool)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<DsaPooledTopkPageTableSpec>(call_name, config.compute_dtype())?;
        let pinned = config.backends.clone();
        let kernel = DsaPooledTopkPageTableKernel::build(name.clone(), config, bridge)?;
        check_pinned_backend(&kernel.config.backends, &pinned, kernel.kind(), &name)?;
        Ok(Box::new(BuiltPooledTopkPageTableOp { name, kernel, tokens_per_pool: self.tokens_per_pool }))
    }
}

struct BuiltPooledTopkPageTableOp {
    name: String,
    kernel: DsaPooledTopkPageTableKernel,
    tokens_per_pool: u32,
}

impl BuiltOp for BuiltPooledTopkPageTableOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let batch_size = batch.decode_request_count();
        let context_len = decode_pool_count(batch.longest_decode_context().unwrap_or(0), self.tokens_per_pool);
        eval_atomic_op(&self.kernel, DsaPooledTopkPageTableKernelInput { batch_size, context_len }, active && self.launches_slot(batch, 0), evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        !batch.decode_requests.is_empty()
    }
}
