//! Kernels for draft models that compute a whole block of queries in one forward (block-diffusion proposers such as DFlash): the context KV
//! write merged over all layers, the grouped convolution tail, vocabulary top-k, and pairwise candidate scoring.

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    GroupedConvResidualRmsNormKernel, GroupedConvResidualRmsNormKernelConfig, GroupedConvResidualRmsNormKernelInput, GroupedConvResidualRmsNormSpec,
    LayeredKvNormRopeCacheWriteKernel, LayeredKvNormRopeCacheWriteKernelConfig, LayeredKvNormRopeCacheWriteKernelInput, LayeredKvNormRopeCacheWriteSpec,
    LogitsTopkKernel, LogitsTopkKernelConfig, LogitsTopkKernelInput, LogitsTopkSpec, SingleGemmKernel, SingleGemmKernelConfig, SingleGemmKernelInput,
    SingleGemmSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription};
use crate::unison::op::AttentionHeads;

/// One launch handles every layer's key / value: k norm, RoPE, write to each layer's paged cache → L1 `layered_kv_norm_rope_cache_write`.
/// key_value [rows, num_layers·2·kv_heads·head_dim].
pub fn layered_kv_norm_rope_cache_write(name: &str, key_value: Tensor, key_norm_weight: Tensor, num_layers: u32, heads: &AttentionHeads, kv_dtype: DType,
    page_tokens: u32) {
    let key_value_info = dsl::tensor_info(key_value);
    assert_eq!(key_value_info.last_fixed_dimension().get(), num_layers * 2 * heads.kv_heads.get() * heads.head_dim.get(), "{name}: width should be num_layers·2·kv_heads·head_dim");
    let op_description = LayeredKvNormRopeCacheWriteOpDescription {
        config: LayeredKvNormRopeCacheWriteKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_layers,
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            page_size: page_tokens,
            input_dtype: key_value_info.dtype,
            kv_dtype,
        },
        row_count_source: key_value_info.row_count_source(),
    };
    dsl::record_op(name, Box::new(op_description), vec![key_value, key_norm_weight], vec![], vec![]);
}

struct LayeredKvNormRopeCacheWriteOpDescription {
    config: LayeredKvNormRopeCacheWriteKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for LayeredKvNormRopeCacheWriteOpDescription {
    fn fold_key(&self) -> String {
        format!("layered_kv_norm_rope_cache_write {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<LayeredKvNormRopeCacheWriteSpec>(call_name, config.compute_dtype())?;
        let kernel = LayeredKvNormRopeCacheWriteKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltLayeredKvNormRopeCacheWriteOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltLayeredKvNormRopeCacheWriteOp {
    name: String,
    kernel: LayeredKvNormRopeCacheWriteKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltLayeredKvNormRopeCacheWriteOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, LayeredKvNormRopeCacheWriteKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// Grouped convolution shape: group_size channels per group and taps taps; taps do not cross a query block of block_len rows.
#[derive(Clone, Copy, Debug)]
pub struct BlockGroupedConv {
    pub group_size: u32,
    pub taps: u32,
    pub block_len: u32,
}

/// Grouped convolution tail, residual add and RMSNorm in one launch → L1 `grouped_conv_residual_rms_norm`. Returns the normalized [rows,
/// hidden]; residual is updated in place.
pub fn grouped_conv_residual_rms_norm(name: &str, sublayer_output: Tensor, taps: Tensor, residual: Tensor, norm_weight: Tensor, conv: BlockGroupedConv) -> Tensor {
    let residual_info = dsl::tensor_info(residual);
    dsl::expect_shape(name, sublayer_output, &residual_info.shape);
    let op_description = GroupedConvResidualRmsNormOpDescription {
        config: GroupedConvResidualRmsNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            hidden: residual_info.last_fixed_dimension().clone(),
            group_size: conv.group_size,
            taps: conv.taps,
            block_len: conv.block_len,
            dtype: residual_info.dtype,
        },
        row_count_source: residual_info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: residual_info.shape.clone(), dtype: residual_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![sublayer_output, taps, residual, norm_weight], vec![output], vec![residual])[0]
}

struct GroupedConvResidualRmsNormOpDescription {
    config: GroupedConvResidualRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for GroupedConvResidualRmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("grouped_conv_residual_rms_norm {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GroupedConvResidualRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = GroupedConvResidualRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGroupedConvResidualRmsNormOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltGroupedConvResidualRmsNormOp {
    name: String,
    kernel: GroupedConvResidualRmsNormKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltGroupedConvResidualRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, GroupedConvResidualRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// The top_k largest candidates per row → L1 `logits_topk`. Returns (scores, ids), both [rows, top_k] (ids are int32, declared as fp32).
pub fn logits_topk(name: &str, logits: Tensor, top_k: u32) -> (Tensor, Tensor) {
    let logits_info = dsl::tensor_info(logits);
    let op_description = LogitsTopkOpDescription {
        config: LogitsTopkKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_columns: logits_info.last_fixed_dimension().clone(),
            top_k,
            dtype: logits_info.dtype,
        },
        row_count_source: logits_info.row_count_source(),
    };
    let output = |suffix: &str, dtype: DType| NewOutput { name: format!("{name}.{suffix}"), shape: vec![logits_info.shape[0].clone(), Extent::Fixed(Dim::lit(top_k))], dtype };
    let outputs = dsl::record_op(name, Box::new(op_description), vec![logits], vec![output("values", logits_info.dtype), output("ids", DType::Fp32)], vec![]);
    (outputs[0], outputs[1])
}

struct LogitsTopkOpDescription {
    config: LogitsTopkKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for LogitsTopkOpDescription {
    fn fold_key(&self) -> String {
        format!("logits_topk {:?} row_count_source={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<LogitsTopkSpec>(call_name, config.compute_dtype())?;
        let kernel = LogitsTopkKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltLogitsTopkOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltLogitsTopkOp {
    name: String,
    kernel: LogitsTopkKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltLogitsTopkOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, LogitsTopkKernelInput { num_rows: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
}

/// Scores each row's top_k predecessors against its top_k successors: [top_k, rank] × [rank, top_k]. Priced as one gemm of rows·top_k rows
/// with the same n, k and multiply-add count → L1 `single_gemm`. codebook_rows [rows, 2·top_k·rank]; returns [rows, top_k·top_k].
pub fn pairwise_candidate_scores(name: &str, codebook_rows: Tensor, projected: Tensor, top_k: u32, rank: u32) -> Tensor {
    let codebook_info = dsl::tensor_info(codebook_rows);
    assert_eq!(codebook_info.last_fixed_dimension().get(), 2 * top_k * rank, "{name}: codebook row width should be 2·top_k·rank");
    let op_description = PairwiseCandidateScoresOpDescription {
        config: SingleGemmKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            n: Dim::lit(top_k),
            k: Dim::lit(rank),
            dtype: codebook_info.dtype,
        },
        row_count_source: codebook_info.row_count_source(),
        top_k,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![codebook_info.shape[0].clone(), Extent::Fixed(Dim::lit(top_k * top_k))], dtype: codebook_info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![codebook_rows, projected], vec![output], vec![])[0]
}

struct PairwiseCandidateScoresOpDescription {
    config: SingleGemmKernelConfig,
    row_count_source: RowCountSource,
    top_k: u32,
}

impl OpDescription for PairwiseCandidateScoresOpDescription {
    fn fold_key(&self) -> String {
        format!("pairwise_candidate_scores {:?} row_count_source={:?} top_k={:?}", self.config, self.row_count_source, self.top_k)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<SingleGemmSpec>(call_name, config.compute_dtype())?;
        let kernel = SingleGemmKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltPairwiseCandidateScoresOp { name, kernel, row_count_source: self.row_count_source, top_k: self.top_k }))
    }
}

struct BuiltPairwiseCandidateScoresOp {
    name: String,
    kernel: SingleGemmKernel,
    row_count_source: RowCountSource,
    top_k: u32,
}

impl BuiltOp for BuiltPairwiseCandidateScoresOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, SingleGemmKernelInput { m: batch.resolve_row_count(self.row_count_source) * self.top_k }, active, evaluator);
    }
}
