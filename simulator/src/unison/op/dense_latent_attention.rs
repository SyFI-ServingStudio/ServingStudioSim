//! MLA without latent absorption (vLLM's `forward_mha`): latents expand into per-head keys and values for dense attention on prefill
//! requests.
//!
//! - `dense_attention` → L1 `contiguous_varlen_attention`;
//! - `gather_latent_cache` → L1 `mla_cache_gather_dequant`;
//! - `merge_attention_states` → L1 `attention_state_merge`.
//!
//! These three kinds have no rows in profile.db yet: a deployment that takes this path gets an error, not 0 ms or another kernel's price.
//! All rows here are prefill rows ([`RowCountSource::PrefillTokens`]); the caller must use `dsl::when` for iterations without any.

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    AttentionStateMergeKernel, AttentionStateMergeKernelConfig, AttentionStateMergeKernelInput, AttentionStateMergeSpec, ContiguousVarlenAttentionKernel,
    ContiguousVarlenAttentionKernelConfig, ContiguousVarlenAttentionKernelInput, ContiguousVarlenAttentionSpec, MlaCacheGatherDequantKernel, MlaCacheGatherDequantKernelConfig,
    MlaCacheGatherDequantKernelInput, MlaCacheGatherDequantSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::math::{DenseAttentionKeys, OpMath};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};

/// This rank's heads and the width of each.
#[derive(Clone, Debug)]
pub struct DenseAttentionHeads {
    pub heads: Dim,
    pub key_dim: Dim,
    pub value_dim: Dim,
    /// The most keys per request: the kernel's grid goes only this far.
    pub max_key_tokens: u32,
}

/// query is [PrefillTokens, heads·key_dim]; each row of keys_and_values is key ‖ value per head ([rows, heads·(key_dim + value_dim)], rows
/// being new tokens or the prefix). Returns ([PrefillTokens, heads·value_dim], logsumexp [PrefillTokens, heads] fp32 when returns_lse).
pub fn dense_attention(name: &str, query: Tensor, keys_and_values: Tensor, heads: &DenseAttentionHeads, keys: DenseAttentionKeys, returns_lse: bool) -> (Tensor, Option<Tensor>) {
    let rows = Extent::BatchRows(RowCountSource::PrefillTokens);
    dsl::expect_shape(name, query, &[rows.clone(), Extent::Fixed(heads.heads.clone() * heads.key_dim.clone())]);
    let key_value_width = heads.heads.get() * (heads.key_dim.get() + heads.value_dim.get());
    assert_eq!(keys_and_values.last_dim().get(), key_value_width, "{name}: each row should be key ‖ value per head");
    let op_description = DenseAttentionOpDescription {
        config: ContiguousVarlenAttentionKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: heads.heads.clone(),
            head_dim_qk: heads.key_dim.clone(),
            head_dim_v: heads.value_dim.clone(),
            causal: keys == DenseAttentionKeys::NewTokensCausal,
            return_lse: returns_lse,
            max_key_tokens: heads.max_key_tokens,
            dtype: query.dtype(),
        },
        keys,
    };
    let mut outputs = vec![NewOutput { name: format!("{name}.output"), shape: vec![rows.clone(), Extent::Fixed(heads.heads.clone() * heads.value_dim.clone())], dtype: query.dtype() }];
    if returns_lse {
        outputs.push(NewOutput { name: format!("{name}.lse"), shape: vec![rows, Extent::Fixed(heads.heads.clone())], dtype: DType::Fp32 });
    }
    let math = OpMath::DenseAttention { softmax_scale: f64::from(heads.key_dim.get()).powf(-0.5), keys, returns_lse };
    let outputs = dsl::record_op_with_math(name, Box::new(op_description), math, vec![query, keys_and_values], outputs, vec![]);
    (outputs[0], outputs.get(1).copied())
}

struct DenseAttentionOpDescription {
    config: ContiguousVarlenAttentionKernelConfig,
    keys: DenseAttentionKeys,
}

impl OpDescription for DenseAttentionOpDescription {
    fn fold_key(&self) -> String {
        format!("contiguous_varlen_attention {:?} {:?}", self.config, self.keys)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["query", "keys_and_values"], writes: if self.config.return_lse { &["output", "lse"] } else { &["output"] } }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ContiguousVarlenAttentionSpec>(call_name, config.compute_dtype())?;
        let kernel = ContiguousVarlenAttentionKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltDenseAttentionOp { name, kernel, keys: self.keys }))
    }
}

struct BuiltDenseAttentionOp {
    name: String,
    kernel: ContiguousVarlenAttentionKernel,
    keys: DenseAttentionKeys,
}

impl BuiltDenseAttentionOp {
    /// One launch for all requests: total queries, and the mean key count weighted by queries (keeping total query × key).
    fn input(&self, batch: &IterationBatch) -> ContiguousVarlenAttentionKernelInput {
        let requests = batch.prefill_chunk_pairs.iter().map(|&(prefix_tokens, appended_tokens)| match self.keys {
            DenseAttentionKeys::NewTokensCausal => (appended_tokens, appended_tokens),
            DenseAttentionKeys::CachedPrefix => (if prefix_tokens > 0 { appended_tokens } else { 0 }, prefix_tokens),
        });
        let (queries, pairs) = requests.fold((0_u64, 0_u64), |(queries, pairs), (query, key)| (queries + u64::from(query), pairs + u64::from(query) * u64::from(key)));
        ContiguousVarlenAttentionKernelInput { num_query_tokens: queries as u32, num_key_tokens: pairs.div_ceil(queries.max(1)) as u32 }
    }
}

impl BuiltOp for BuiltDenseAttentionOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, self.input(batch), active, evaluator);
    }
}

/// The prefix's latents [PrefillPrefixTokens, latent], converted to output_dtype. cache is [Requests, maximum context, latent].
pub fn gather_latent_cache(name: &str, cache: Tensor, block_size: u32, cache_scale: f64, output_dtype: DType) -> Tensor {
    let op_description = GatherLatentCacheOpDescription {
        config: MlaCacheGatherDequantKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            kv_lora_rank: cache.last_dim(),
            block_size,
            kv_dtype: cache.dtype(),
            output_dtype,
        },
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![Extent::BatchRows(RowCountSource::PrefillPrefixTokens), Extent::Fixed(cache.last_dim())], dtype: output_dtype };
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::GatherLatentCache { cache_scale }, vec![cache], vec![output], vec![])[0]
}

struct GatherLatentCacheOpDescription {
    config: MlaCacheGatherDequantKernelConfig,
}

impl OpDescription for GatherLatentCacheOpDescription {
    fn fold_key(&self) -> String {
        format!("mla_cache_gather_dequant {:?}", self.config)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["cache"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<MlaCacheGatherDequantSpec>(call_name, config.compute_dtype())?;
        let kernel = MlaCacheGatherDequantKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGatherLatentCacheOp { name, kernel }))
    }
}

struct BuiltGatherLatentCacheOp {
    name: String,
    kernel: MlaCacheGatherDequantKernel,
}

impl BuiltOp for BuiltGatherLatentCacheOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, MlaCacheGatherDequantKernelInput { num_tokens: batch.resolve_row_count(RowCountSource::PrefillPrefixTokens) }, active, evaluator);
    }
}

/// Merges the (output, logsumexp) of two [`dense_attention`] calls into output's prefill rows.
pub fn merge_attention_states(name: &str, prefix: (Tensor, Tensor), suffix: (Tensor, Tensor), heads: &DenseAttentionHeads, output: Tensor) {
    let op_description = MergeAttentionStatesOpDescription {
        config: AttentionStateMergeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: heads.heads.clone(),
            head_dim: heads.value_dim.clone(),
            dtype: prefix.0.dtype(),
        },
    };
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::MergeByLogsumexp, vec![prefix.0, prefix.1, suffix.0, suffix.1], vec![], vec![output]);
}

struct MergeAttentionStatesOpDescription {
    config: AttentionStateMergeKernelConfig,
}

impl OpDescription for MergeAttentionStatesOpDescription {
    fn fold_key(&self) -> String {
        format!("attention_state_merge {:?}", self.config)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["prefix_output", "prefix_lse", "suffix_output", "suffix_lse"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<AttentionStateMergeSpec>(call_name, config.compute_dtype())?;
        let kernel = AttentionStateMergeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltMergeAttentionStatesOp { name, kernel }))
    }
}

struct BuiltMergeAttentionStatesOp {
    name: String,
    kernel: AttentionStateMergeKernel,
}

impl BuiltOp for BuiltMergeAttentionStatesOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, AttentionStateMergeKernelInput { num_tokens: batch.prefill_token_count() }, active, evaluator);
    }
}
