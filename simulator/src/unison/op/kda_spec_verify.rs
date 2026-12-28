//! KDA attention under speculative verify: decode requests have a fixed verify row count; prefill requests are packed into one
//! varlen launch.
//!
//! Unlike plain decode in `kda.rs`, each kind of request has its own kernel, which writes zero in an iteration without that kind.
//! RecoverSSM verify reads each request's state once; [`kda_recoverssm_commit`] later folds the accepted rows into the state. The short
//! convolution launches on its own or fused with verify ([`kda_recoverssm_conv_verify`]). Recurrent verify, which stores the state at every
//! position, is [`kda_recurrent_decode`](crate::unison::op::kda_recurrent_decode). The verify row count is a constant of the recording: the
//! engine launches `1 + draft count` rows even when a request verifies fewer.

use crate::timing::bridge::DType;
use crate::timing::kernels::gdn_causal_conv_prefill::launches_per_sequence;
use crate::timing::kernels::{
    KdaRecoverSSMCommitKernel, KdaRecoverSSMCommitKernelConfig, KdaRecoverSSMCommitKernelInput, KdaRecoverSSMCommitSpec, KdaRecoverSSMConvVerifyKernel,
    KdaRecoverSSMConvVerifyKernelConfig, KdaRecoverSSMConvVerifyKernelInput, KdaRecoverSSMConvVerifySpec,
    GdnCausalConvPrefillKernel, GdnCausalConvPrefillKernelConfig, GdnCausalConvPrefillKernelInput, GdnCausalConvPrefillSpec, KdaRecoverSSMVerifyKernel, KdaRecoverSSMVerifyKernelConfig, KdaRecoverSSMVerifyKernelInput, KdaRecoverSSMVerifySpec, KdaChunkPrefillKernel, KdaChunkPrefillKernelConfig, KdaChunkPrefillKernelInput, KdaChunkPrefillSpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, GdnCausalConvPrefillLog, KernelConfig, LeafMetrics, PerfApiBridge, Probe};
use crate::unison::batch::IterationBatch;
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::kda::{state_heads, KdaDecay, ShortConvWeight};
use crate::unison::op::math::OpMath;
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};

// ───────────────────────── Causal convolution ─────────────────────────

/// The prefill requests' causal convolution → L1 `gdn_causal_conv_prefill`: packed into one sequence and one launch (batch 1, sequence
/// length = all prefill tokens), or the sum of one launch per sequence when the backend launches per sequence. Writes `output`, the prefill
/// rows of the convolution output. The initial window is concatenated to the input in the activation's dtype, so state_dtype is that dtype.
pub fn short_conv_packed_prefill(name: &str, input: Tensor, conv: &ShortConvWeight, output: Tensor, kernel_size: Dim) {
    let input_info = dsl::tensor_info(input);
    conv.check(name, input_info.last_fixed_dimension(), &kernel_size);
    let op_description = ShortConvPackedPrefillOpDescription {
        config: GdnCausalConvPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            channels: input_info.last_fixed_dimension().clone(),
            kernel_size,
            dtype: input_info.dtype,
            state_dtype: input_info.dtype,
            weight_dtype: conv.dtype_unless(input_info.dtype),
        },
    };
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::ShortConv(conv.math), vec![input, conv.weight], vec![], vec![output]);
}

struct ShortConvPackedPrefillOpDescription {
    config: GdnCausalConvPrefillKernelConfig,
}

impl OpDescription for ShortConvPackedPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("gdn_causal_conv_prefill {:?}", self.config)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input", "weight"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GdnCausalConvPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = GdnCausalConvPrefillKernel::build(name.clone(), config, bridge)?;
        // The candidate backends after overrides decide how it launches; a disagreement is an error (as in `kda.rs`).
        let backends = kernel.config.backends.clone();
        let per_sequence = launches_per_sequence(backends[0]);
        if backends.iter().any(|backend| launches_per_sequence(backend) != per_sequence) {
            return Err(BuildError::MixedBackendProperty { kind: "gdn_causal_conv_prefill", role: name, backends, property: "they launch once per sequence" });
        }
        Ok(Box::new(BuiltShortConvPackedPrefillOp { name, kernel, per_sequence }))
    }
}

struct BuiltShortConvPackedPrefillOp {
    name: String,
    kernel: GdnCausalConvPrefillKernel,
    per_sequence: bool,
}

impl BuiltOp for BuiltShortConvPackedPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        if !self.per_sequence {
            let sequence_length = batch.prefill_token_count();
            return eval_atomic_op(&self.kernel, GdnCausalConvPrefillKernelInput { batch_size: 1, sequence_length }, active && sequence_length > 0, evaluator);
        }
        let mut metrics = LeafMetrics::ZERO;
        if active {
            for &(_, sequence_length) in &batch.prefill_chunk_pairs {
                metrics.add_fanin(self.kernel.eval(&GdnCausalConvPrefillKernelInput { batch_size: 1, sequence_length }));
            }
        }
        evaluator.push(metrics, || GdnCausalConvPrefillLog {
            sequence_lengths: batch.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).collect(),
            decode_rows: 0,
        }.into());
    }
}

// ───────────────────────── Recurrence ─────────────────────────

/// The decode requests' recurrent verify → L1 `kda_recoverssm_verify`: verify_width rows per request from `state`, which is not committed.
/// qkv: [rows, 3·heads·head_dim]. Returns [rows, heads·head_dim]; [`kda_packed_prefill`] writes the prefill rows of the same output.
#[allow(clippy::too_many_arguments)]
pub fn kda_recoverssm_verify(name: &str, qkv: Tensor, beta: Tensor, gate: Tensor, decay: &KdaDecay, state: Tensor, heads: Dim, head_dim: Dim, verify_width: u32) -> Tensor {
    decay.check(name, &heads, &head_dim);
    let qkv_info = dsl::tensor_info(qkv);
    assert_eq!(qkv_info.last_fixed_dimension().get(), 3 * heads.get() * head_dim.get(), "{name}: qkv must be 3·heads·head_dim wide");
    let op_description = KdaRecoverSsmVerifyOpDescription {
        config: KdaRecoverSSMVerifyKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: heads.clone(),
            head_dim: head_dim.clone(),
            spec_query_len: verify_width.into(),
            dtype: qkv_info.dtype,
            state_dtype: dsl::tensor_info(state).dtype,
        },
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![qkv_info.shape[0].clone(), Extent::Fixed(heads * head_dim)], dtype: qkv_info.dtype };
    dsl::record_op_with_math(name, Box::new(op_description), decay.math(), vec![qkv, beta, gate, decay.a_log, decay.dt_bias, state], vec![output], vec![])[0]
}

struct KdaRecoverSsmVerifyOpDescription {
    config: KdaRecoverSSMVerifyKernelConfig,
}

impl OpDescription for KdaRecoverSsmVerifyOpDescription {
    fn fold_key(&self) -> String {
        format!("kda_recoverssm_verify {:?}", self.config)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["qkv", "beta", "gate", "a_log", "dt_bias", "state"], writes: &["output"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<KdaRecoverSSMVerifySpec>(call_name, config.compute_dtype())?;
        let kernel = KdaRecoverSSMVerifyKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltKdaRecoverSsmVerifyOp { name, kernel }))
    }
}

struct BuiltKdaRecoverSsmVerifyOp {
    name: String,
    kernel: KdaRecoverSSMVerifyKernel,
}

impl BuiltOp for BuiltKdaRecoverSsmVerifyOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let batch_size = batch.decode_request_count();
        eval_atomic_op(&self.kernel, KdaRecoverSSMVerifyKernelInput { batch_size }, active && batch_size > 0, evaluator);
    }
}

/// Short convolution and RecoverSSM verify in one launch → L1 `kda_recoverssm_conv_verify`. qkv is the [rows, 3·heads·head_dim]
/// before the convolution. Returns [rows, heads·head_dim].
#[allow(clippy::too_many_arguments)]
pub fn kda_recoverssm_conv_verify(name: &str, qkv: Tensor, beta: Tensor, gate: Tensor, decay: &KdaDecay, state: Tensor, conv: &ShortConvWeight, conv_state: Tensor, verify_width: u32) -> Tensor {
    let (num_heads, head_dim) = state_heads(name, state);
    decay.check(name, &num_heads, &head_dim);
    let qkv_info = dsl::tensor_info(qkv);
    assert_eq!(qkv_info.last_fixed_dimension().get(), 3 * num_heads.get() * head_dim.get(), "{name}: qkv must be 3·heads·head_dim wide");
    let output = NewOutput { name: format!("{name}.output"), shape: vec![qkv_info.shape[0].clone(), Extent::Fixed(num_heads.clone() * head_dim.clone())], dtype: qkv_info.dtype };
    let op_description = KdaRecoverSsmConvVerifyOpDescription {
        config: KdaRecoverSSMConvVerifyKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads,
            head_dim,
            spec_query_len: verify_width.into(),
            dtype: qkv_info.dtype,
            conv_weight_dtype: conv.weight.dtype(),
        },
    };
    let math = OpMath::ShortConvKda { conv: conv.math, gate_lower_bound: decay.gate_lower_bound };
    let reads = vec![qkv, beta, gate, decay.a_log, decay.dt_bias, state, conv.weight, conv_state];
    dsl::record_op_with_math(name, Box::new(op_description), math, reads, vec![output], vec![conv_state])[0]
}

struct KdaRecoverSsmConvVerifyOpDescription {
    config: KdaRecoverSSMConvVerifyKernelConfig,
}

impl OpDescription for KdaRecoverSsmConvVerifyOpDescription {
    fn fold_key(&self) -> String {
        format!("kda_recoverssm_conv_verify {:?}", self.config)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["qkv", "beta", "gate", "a_log", "dt_bias", "state", "conv_weight", "conv_state"], writes: &["output", "conv_state"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<KdaRecoverSSMConvVerifySpec>(call_name, config.compute_dtype())?;
        let kernel = KdaRecoverSSMConvVerifyKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltKdaRecoverSsmConvVerifyOp { name, kernel }))
    }
}

struct BuiltKdaRecoverSsmConvVerifyOp {
    name: String,
    kernel: KdaRecoverSSMConvVerifyKernel,
}

impl BuiltOp for BuiltKdaRecoverSsmConvVerifyOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let batch_size = batch.decode_request_count();
        eval_atomic_op(&self.kernel, KdaRecoverSSMConvVerifyKernelInput { batch_size }, active && batch_size > 0, evaluator);
    }
}

/// Folds each decode request's accepted rows into the recurrent state → L1 `kda_recoverssm_commit`: one launch for all layers of a cache
/// group (`states`). Priced by the batch's (decode requests, mean accepted rows); without decode it writes zero and records the mean as 1.
pub fn kda_recoverssm_commit(name: &str, states: &[Tensor], activation_dtype: DType, verify_width: u32) {
    let (num_heads, head_dim) = state_heads(name, states[0]);
    for &state in states {
        dsl::expect_shape(name, state, &states[0].shape());
    }
    let op_description = KdaRecoverSsmCommitOpDescription {
        config: KdaRecoverSSMCommitKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads,
            head_dim,
            spec_query_len: verify_width.into(),
            num_layers: Dim::lit(states.len() as u32),
            dtype: activation_dtype,
            state_dtype: states[0].dtype(),
        },
    };
    dsl::record_op(name, Box::new(op_description), states.to_vec(), vec![], states.to_vec());
}

struct KdaRecoverSsmCommitOpDescription {
    config: KdaRecoverSSMCommitKernelConfig,
}

impl OpDescription for KdaRecoverSsmCommitOpDescription {
    fn fold_key(&self) -> String {
        format!("kda_recoverssm_commit {:?}", self.config)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<KdaRecoverSSMCommitSpec>(call_name, config.compute_dtype())?;
        let kernel = KdaRecoverSSMCommitKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltKdaRecoverSsmCommitOp { name, kernel }))
    }
}

struct BuiltKdaRecoverSsmCommitOp {
    name: String,
    kernel: KdaRecoverSSMCommitKernel,
}

impl BuiltOp for BuiltKdaRecoverSsmCommitOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let batch_size = batch.decode_request_count();
        let committed_rows: u32 = batch.decode_requests.iter().map(|request| request.committed_rows).sum();
        let mean_commit_len = if batch_size == 0 { 1.0 } else { f64::from(committed_rows) / f64::from(batch_size) };
        eval_atomic_op(&self.kernel, KdaRecoverSSMCommitKernelInput { batch_size, mean_commit_len }, active && batch_size > 0, evaluator);
    }
}

/// The prefill requests' chunked recurrence → L1 `kda_chunk_prefill`, with prefill tokens only (decode uses
/// [`kda_recoverssm_verify`], so num_decode_sequences = 0). Writes `output` and updates `state` in place.
#[allow(clippy::too_many_arguments)]
pub fn kda_packed_prefill(name: &str, qkv: Tensor, beta: Tensor, gate: Tensor, decay: &KdaDecay, state: Tensor, output: Tensor, heads: Dim, head_dim: Dim) {
    decay.check(name, &heads, &head_dim);
    let qkv_info = dsl::tensor_info(qkv);
    assert_eq!(qkv_info.last_fixed_dimension().get(), 3 * heads.get() * head_dim.get(), "{name}: qkv must be 3·heads·head_dim wide");
    let op_description = KdaPackedPrefillOpDescription {
        config: KdaChunkPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_heads: heads,
            head_dim,
            dtype: qkv_info.dtype,
            many_decodes: false,
            strided_qkv: false,
        },
    };
    dsl::record_op_with_math(name, Box::new(op_description), decay.math(), vec![qkv, beta, gate, decay.a_log, decay.dt_bias, state], vec![], vec![output, state]);
}

struct KdaPackedPrefillOpDescription {
    config: KdaChunkPrefillKernelConfig,
}

impl OpDescription for KdaPackedPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("kda_chunk_prefill num_decode_sequences=0 {:?}", self.config)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["qkv", "beta", "gate", "a_log", "dt_bias", "state"], writes: &["output", "state"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<KdaChunkPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = KdaChunkPrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltKdaPackedPrefillOp { name, kernel }))
    }
}

struct BuiltKdaPackedPrefillOp {
    name: String,
    kernel: KdaChunkPrefillKernel,
}

impl BuiltOp for BuiltKdaPackedPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let num_tokens = batch.prefill_token_count();
        let max_sequence_length = batch.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).max().unwrap_or(0);
        let input = KdaChunkPrefillKernelInput { num_tokens, max_sequence_length, num_decode_sequences: 0 };
        eval_atomic_op(&self.kernel, input, active && num_tokens > 0, evaluator);
    }
}

// ───────────────────────── Gated output norm ─────────────────────────
