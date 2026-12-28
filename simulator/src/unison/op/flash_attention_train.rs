//! Fixed-length causal attention for training → L1 `flash_attention_train_forward` / `flash_attention_train_backward`
//! (Megatron-LM calling FlashAttention through Transformer Engine).
//!
//! All sequences in a micro-batch have the same length: the length is config, passed by the model; the sequence count is the per-iteration
//! Input, from `RowCountSource::Requests` (in a training batch one sequence is one request).

use crate::timing::bridge::DType;
use crate::timing::kernels::{
    FlashAttentionTrainBackwardKernel, FlashAttentionTrainBackwardKernelConfig, FlashAttentionTrainBackwardKernelInput,
    FlashAttentionTrainForwardKernel, FlashAttentionTrainForwardKernelConfig, FlashAttentionTrainForwardKernelInput,
};
use crate::timing::kernels::{FlashAttentionTrainBackwardSpec, FlashAttentionTrainForwardSpec};
use crate::timing::{BackendDefaults, BuildError, KernelConfig, CostNode, CostTreeBuilder, Evaluator, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::{eval_atomic_op, AttentionHeads, BuiltOp, OpDescription};

fn check_widths(name: &str, query: Tensor, key: Tensor, value: Tensor, heads: &AttentionHeads) {
    let query_width = heads.query_heads.get() * heads.head_dim.get();
    let kv_width = heads.kv_heads.get() * heads.head_dim.get();
    assert_eq!(dsl::tensor_info(query).last_fixed_dimension().get(), query_width, "{name}: query width should be query_heads·head_dim");
    assert_eq!(dsl::tensor_info(key).last_fixed_dimension().get(), kv_width, "{name}: key width should be kv_heads·head_dim");
    assert_eq!(dsl::tensor_info(value).last_fixed_dimension().get(), kv_width, "{name}: value width should be kv_heads·head_dim");
}

/// Forward: reads query / key / value ([tokens, heads·head_dim]); outputs output [tokens, query_heads·head_dim] and the logsumexp of each
/// (token, query head) ([tokens, query_heads] fp32, kept for backward). Returns (output, logsumexp).
pub fn flash_attention_train_forward(name: &str, query: Tensor, key: Tensor, value: Tensor, heads: &AttentionHeads, sequence_length: u32)
    -> (Tensor, Tensor) {
    check_widths(name, query, key, value, heads);
    let query_info = dsl::tensor_info(query);
    let op_description = FlashAttentionTrainForwardOpDescription {
        config: FlashAttentionTrainForwardKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            sequence_length,
            causal: true,
            dtype: query_info.dtype,
        },
    };
    let rows = query_info.shape[0].clone();
    let output = NewOutput {
        name: format!("{name}.output"),
        shape: vec![rows.clone(), Extent::Fixed(heads.query_heads.clone() * heads.head_dim.clone())],
        dtype: query_info.dtype,
    };
    let logsumexp = NewOutput { name: format!("{name}.logsumexp"), shape: vec![rows, Extent::Fixed(heads.query_heads.clone())], dtype: DType::Fp32 };
    let outputs = dsl::record_op(name, Box::new(op_description), vec![query, key, value], vec![output, logsumexp], vec![]);
    (outputs[0], outputs[1])
}

/// Backward: reads output_grad and forward's query / key / value / output / logsumexp; outputs one packed [query | key | value] gradient
/// (parts "query", "key", "value"; the qkv_proj backward that follows reads the whole tensor).
#[allow(clippy::too_many_arguments)]
pub fn flash_attention_train_backward(name: &str, output_grad: Tensor, query: Tensor, key: Tensor, value: Tensor, output: Tensor,
    logsumexp: Tensor, heads: &AttentionHeads, sequence_length: u32) -> Tensor {
    check_widths(name, query, key, value, heads);
    dsl::expect_shape(name, output_grad, &dsl::tensor_info(output).shape);
    let query_info = dsl::tensor_info(query);
    let op_description = FlashAttentionTrainBackwardOpDescription {
        config: FlashAttentionTrainBackwardKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qo_heads: heads.query_heads.clone(),
            num_kv_heads: heads.kv_heads.clone(),
            head_dim: heads.head_dim.clone(),
            sequence_length,
            causal: true,
            dtype: query_info.dtype,
        },
    };
    let query_width = heads.query_heads.clone() * heads.head_dim.clone();
    let kv_width = heads.kv_heads.clone() * heads.head_dim.clone();
    let packed_gradient = NewOutput {
        name: format!("{name}.output"),
        shape: vec![query_info.shape[0].clone(), Extent::Fixed(query_width.clone() + 2 * kv_width.clone())],
        dtype: query_info.dtype,
    };
    let packed_gradient = dsl::record_op(name, Box::new(op_description), vec![output_grad, query, key, value, output, logsumexp],
        vec![packed_gradient], vec![])[0];
    dsl::define_parts(packed_gradient, &[("query", query_width), ("key", kv_width.clone()), ("value", kv_width)]);
    packed_gradient
}

struct FlashAttentionTrainForwardOpDescription {
    config: FlashAttentionTrainForwardKernelConfig,
}

impl OpDescription for FlashAttentionTrainForwardOpDescription {
    fn fold_key(&self) -> String {
        format!("flash_attention_train_forward {:?} num_sequences=Requests", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<FlashAttentionTrainForwardSpec>(call_name, config.compute_dtype())?;
        let kernel = FlashAttentionTrainForwardKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFlashAttentionTrainForwardOp { name, kernel }))
    }
}

struct BuiltFlashAttentionTrainForwardOp {
    name: String,
    kernel: FlashAttentionTrainForwardKernel,
}

impl BuiltOp for BuiltFlashAttentionTrainForwardOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_sequences = batch.resolve_row_count(RowCountSource::Requests);
        eval_atomic_op(&self.kernel, FlashAttentionTrainForwardKernelInput { num_sequences }, active, evaluator);
    }
}

struct FlashAttentionTrainBackwardOpDescription {
    config: FlashAttentionTrainBackwardKernelConfig,
}

impl OpDescription for FlashAttentionTrainBackwardOpDescription {
    fn fold_key(&self) -> String {
        format!("flash_attention_train_backward {:?} num_sequences=Requests", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<FlashAttentionTrainBackwardSpec>(call_name, config.compute_dtype())?;
        let kernel = FlashAttentionTrainBackwardKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltFlashAttentionTrainBackwardOp { name, kernel }))
    }
}

struct BuiltFlashAttentionTrainBackwardOp {
    name: String,
    kernel: FlashAttentionTrainBackwardKernel,
}

impl BuiltOp for BuiltFlashAttentionTrainBackwardOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_sequences = batch.resolve_row_count(RowCountSource::Requests);
        eval_atomic_op(&self.kernel, FlashAttentionTrainBackwardKernelInput { num_sequences }, active, evaluator);
    }
}
