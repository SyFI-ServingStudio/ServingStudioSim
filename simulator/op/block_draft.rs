//! Kernels for draft models that compute a whole block of queries in one forward (block-diffusion proposers such as DFlash): the context KV
//! write merged over all layers, the grouped convolution tail, vocabulary top-k, and pairwise candidate scoring.

use kernel::bridge::DType;
use kernel::kernels::{
    GroupedConvResidualRmsNormKernelConfig, GroupedConvResidualRmsNormKernelInput, GroupedConvResidualRmsNormSpec,
    LayeredKvNormRopeCacheWriteKernelConfig, LayeredKvNormRopeCacheWriteKernelInput, LayeredKvNormRopeCacheWriteSpec,
    LogitsTopkKernelConfig, LogitsTopkKernelInput, LogitsTopkSpec, SingleGemmKernelConfig, SingleGemmKernelInput,
    SingleGemmSpec,
};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::SingleKernelOp;
use crate::AttentionHeads;

/// One launch handles every layer's key / value: k norm, RoPE, write to each layer's paged cache → L1 `layered_kv_norm_rope_cache_write`.
/// key_value [rows, num_layers·2·kv_heads·head_dim].
pub fn layered_kv_norm_rope_cache_write(name: &str, key_value: Tensor, key_norm_weight: Tensor, num_layers: u32, heads: &AttentionHeads, kv_dtype: DType,
    page_tokens: u32) {
    let key_value_info = dsl::tensor_info(key_value);
    assert_eq!(key_value_info.last_fixed_dimension().get(), num_layers * 2 * heads.kv_heads.get() * heads.head_dim.get(), "{name}: width should be num_layers·2·kv_heads·head_dim");
    let op_description = LayeredKvNormRopeCacheWrite {
        config: LayeredKvNormRopeCacheWriteKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_layers,
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            page_size: page_tokens,
            input_dtype: key_value_info.dtype,
            kv_dtype,
            rope_dim: None,
        },
        row_count_source: key_value_info.row_count_source(),
    };
    dsl::record_op(name, Box::new(op_description), vec![key_value, key_norm_weight], vec![], vec![]);
}

/// The same launch for one layer whose key and value are one latent: latent [rows, head_dim], rotated in its last `rope_dim` elements → L1
/// `layered_kv_norm_rope_cache_write` with one layer of one head.
pub fn latent_norm_rope_cache_write(name: &str, latent: Tensor, norm_weight: Tensor, rope_dim: u32, kv_dtype: DType, page_tokens: u32) {
    let latent_info = dsl::tensor_info(latent);
    let op_description = LayeredKvNormRopeCacheWrite {
        config: LayeredKvNormRopeCacheWriteKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_layers: 1,
            num_kv_heads: Dim::lit(1),
            head_dim: latent_info.last_fixed_dimension().clone(),
            page_size: page_tokens,
            input_dtype: latent_info.dtype,
            kv_dtype,
            rope_dim: Some(rope_dim),
        },
        row_count_source: latent_info.row_count_source(),
    };
    dsl::record_op(name, Box::new(op_description), vec![latent, norm_weight], vec![], vec![]);
}

#[derive(Clone, Debug)]
struct LayeredKvNormRopeCacheWrite {
    config: LayeredKvNormRopeCacheWriteKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for LayeredKvNormRopeCacheWrite {
    type Spec = LayeredKvNormRopeCacheWriteSpec;

    fn config(&self) -> &LayeredKvNormRopeCacheWriteKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> LayeredKvNormRopeCacheWriteKernelInput {
        LayeredKvNormRopeCacheWriteKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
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
    let op_description = GroupedConvResidualRmsNorm {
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

#[derive(Clone, Debug)]
struct GroupedConvResidualRmsNorm {
    config: GroupedConvResidualRmsNormKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for GroupedConvResidualRmsNorm {
    type Spec = GroupedConvResidualRmsNormSpec;

    fn config(&self) -> &GroupedConvResidualRmsNormKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GroupedConvResidualRmsNormKernelInput {
        GroupedConvResidualRmsNormKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}

/// The top_k largest candidates per row → L1 `logits_topk`. Returns (scores, ids), both [rows, top_k] (ids are int32, declared as fp32).
pub fn logits_topk(name: &str, logits: Tensor, top_k: u32) -> (Tensor, Tensor) {
    let logits_info = dsl::tensor_info(logits);
    let op_description = LogitsTopk {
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

#[derive(Clone, Debug)]
struct LogitsTopk {
    config: LogitsTopkKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for LogitsTopk {
    type Spec = LogitsTopkSpec;

    fn config(&self) -> &LogitsTopkKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> LogitsTopkKernelInput {
        LogitsTopkKernelInput { num_rows: batch.resolve_row_count(self.row_count_source) }
    }
}

/// Scores each row's top_k predecessors against its top_k successors: [top_k, rank] × [rank, top_k]. Priced as one gemm of rows·top_k rows
/// with the same n, k and multiply-add count → L1 `single_gemm`. codebook_rows [rows, 2·top_k·rank]; returns [rows, top_k·top_k].
pub fn pairwise_candidate_scores(name: &str, codebook_rows: Tensor, projected: Tensor, top_k: u32, rank: u32) -> Tensor {
    let codebook_info = dsl::tensor_info(codebook_rows);
    assert_eq!(codebook_info.last_fixed_dimension().get(), 2 * top_k * rank, "{name}: codebook row width should be 2·top_k·rank");
    let op_description = PairwiseCandidateScores {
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

#[derive(Clone, Debug)]
struct PairwiseCandidateScores {
    config: SingleGemmKernelConfig,
    row_count_source: RowCountSource,
    top_k: u32,
}

impl SingleKernelOp for PairwiseCandidateScores {
    type Spec = SingleGemmSpec;

    fn config(&self) -> &SingleGemmKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> SingleGemmKernelInput {
        SingleGemmKernelInput { m: batch.resolve_row_count(self.row_count_source) * self.top_k }
    }
}

