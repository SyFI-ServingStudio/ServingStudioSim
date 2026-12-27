//! 一次前向算完整块 query 的 draft 模型（DFlash 这类块扩散 proposer）用的 kernel：各层合成一次的上下文 KV 写入、分组卷积收尾、词表
//! top-k、候选两两打分。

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

/// 一次发射处理全部层的 key / value：k norm、RoPE、写进每层的 paged cache → L1 `layered_kv_norm_rope_cache_write`。
/// key_value [rows, 层数·2·kv_heads·head_dim]。
pub fn layered_kv_norm_rope_cache_write(name: &str, key_value: Tensor, key_norm_weight: Tensor, num_layers: u32, heads: &AttentionHeads, kv_dtype: DType,
    page_tokens: u32) {
    let key_value_info = dsl::tensor_info(key_value);
    assert_eq!(key_value_info.last_fixed_dimension().get(), num_layers * 2 * heads.kv_heads.get() * heads.head_dim.get(), "{name}: 宽度应为 层数·2·kv_heads·head_dim");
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

/// 分组卷积的形状：每组 group_size 个通道、taps 个抽头，抽头不跨 block_len 行的 query 块。
#[derive(Clone, Copy, Debug)]
pub struct BlockGroupedConv {
    pub group_size: u32,
    pub taps: u32,
    pub block_len: u32,
}

/// 分组卷积收尾、加进残差、再做 RMSNorm，一次发射 → L1 `grouped_conv_residual_rms_norm`。residual 原地更新，返回归一化后的 [rows, hidden]。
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

/// 每行 logits 选最大的 top_k 个候选 → L1 `logits_topk`。返回 (候选分数, 候选 id)，都是 [rows, top_k]（id 借 fp32 表示 int32）。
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

/// 每行 top_k 个前驱候选和 top_k 个后继候选两两打分：[top_k, rank] × [rank, top_k]。按同样的 n、k 和乘加次数，算作
/// rows·top_k 行的一次 gemm → L1 `single_gemm`。codebook_rows [rows, 2·top_k·rank]，返回 [rows, top_k·top_k]。
pub fn pairwise_candidate_scores(name: &str, codebook_rows: Tensor, projected: Tensor, top_k: u32, rank: u32) -> Tensor {
    let codebook_info = dsl::tensor_info(codebook_rows);
    assert_eq!(codebook_info.last_fixed_dimension().get(), 2 * top_k * rank, "{name}: 码本行的宽度应为 2·top_k·rank");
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
