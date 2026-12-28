//! 投机验证下的 KDA attention：decode 请求每个带固定 verify 行数，prefill 请求打包成一次 varlen 发射。
//!
//! 和 `kda.rs` 里普通解码的签名不同在于：两类请求各走各的 kernel，每个 kernel 只看自己那类请求，
//! 没有那类请求的迭代写零。RecoverSSM 验证每请求只读一次状态，接受几行之后由 [`kda_recoverssm_commit`] 把它们折进状态；短卷积可以单独发射，
//! 也可以和验证合成一次（[`kda_recoverssm_conv_verify`]）。逐位置存状态的递推验证见
//! [`kda_recurrent_decode`](crate::unison::op::kda_recurrent_decode)。verify 行数是录制时的常数：引擎按 `1 + draft 数` 发射，个别请求实际验证的行更少时也一样。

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

// ───────────────────────── 因果卷积 ─────────────────────────

/// prefill 请求的因果卷积 → L1 `gdn_causal_conv_prefill`：打包成一条序列一次发射（batch 1，序列长 = 全部 prefill token）；backend 逐序列
/// 发射时是每个序列一次的和。
/// 结果写进 output（卷积输出里 prefill 的行）。初始窗口按激活的 dtype 拼进输入，所以 state_dtype 就是激活的 dtype。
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
        // 覆盖之后的候选 backend 决定发射方式，不一致时报错（同 `kda.rs` 的短卷积）。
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

// ───────────────────────── 递推 ─────────────────────────

/// decode 请求的递推验证 → L1 `kda_recoverssm_verify`：每请求从 state 起跑 verify_width 行，不提交状态。
/// qkv: [rows, 3·heads·head_dim]。返回 [rows, heads·head_dim]，prefill 的行由 [`kda_packed_prefill`] 写进同一个输出。
#[allow(clippy::too_many_arguments)]
pub fn kda_recoverssm_verify(name: &str, qkv: Tensor, beta: Tensor, gate: Tensor, decay: &KdaDecay, state: Tensor, heads: Dim, head_dim: Dim, verify_width: u32) -> Tensor {
    decay.check(name, &heads, &head_dim);
    let qkv_info = dsl::tensor_info(qkv);
    assert_eq!(qkv_info.last_fixed_dimension().get(), 3 * heads.get() * head_dim.get(), "{name}: qkv 的宽度应为 3·heads·head_dim");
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

/// 短卷积 + RecoverSSM 验证一次发射 → L1 `kda_recoverssm_conv_verify`。qkv 是卷积前的 [rows, 3·heads·head_dim]；
/// 返回 [rows, heads·head_dim]。
#[allow(clippy::too_many_arguments)]
pub fn kda_recoverssm_conv_verify(name: &str, qkv: Tensor, beta: Tensor, gate: Tensor, decay: &KdaDecay, state: Tensor, conv: &ShortConvWeight, conv_state: Tensor, verify_width: u32) -> Tensor {
    let (num_heads, head_dim) = state_heads(name, state);
    decay.check(name, &num_heads, &head_dim);
    let qkv_info = dsl::tensor_info(qkv);
    assert_eq!(qkv_info.last_fixed_dimension().get(), 3 * num_heads.get() * head_dim.get(), "{name}: qkv 的宽度应为 3·heads·head_dim");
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

/// 把每个 decode 请求接受的那几行折进递推状态 → L1 `kda_recoverssm_commit`：states 是同一个 cache 组的各层，一次发射全部提交。
/// 按当前批次的 (decode 请求数, 平均接受行数) 计价；没有 decode 时写零，平均记 1。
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

/// prefill 请求的分块递推 → L1 `kda_chunk_prefill`，只含 prefill 的 token（decode 走 [`kda_recoverssm_verify`]，
/// 所以 num_decode_sequences = 0）。结果写进 output，原地更新 state。
#[allow(clippy::too_many_arguments)]
pub fn kda_packed_prefill(name: &str, qkv: Tensor, beta: Tensor, gate: Tensor, decay: &KdaDecay, state: Tensor, output: Tensor, heads: Dim, head_dim: Dim) {
    decay.check(name, &heads, &head_dim);
    let qkv_info = dsl::tensor_info(qkv);
    assert_eq!(qkv_info.last_fixed_dimension().get(), 3 * heads.get() * head_dim.get(), "{name}: qkv 的宽度应为 3·heads·head_dim");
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

// ───────────────────────── 门控输出 norm ─────────────────────────
