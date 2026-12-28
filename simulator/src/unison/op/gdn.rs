//! Gated DeltaNet 的核心 → prefill 是现有的复合 L2 op `GdnPrefillOp`（causal conv、conv 之后的整理、chunk delta rule 三个 slot）；
//! decode 的 causal conv 和单步递推 → L1 `gdn_causal_conv_decode`、`gdn_recurrent_decode`；输出的按头门控 norm → `gdn_gated_rms_norm`；
//! 投机验证时递推和输出 norm 合成一次 → `gdn_recurrent_decode_gated_norm`；每请求递推状态的取出、清零、写回和 token 行的
//! 挑选、写回 → `indexed_row_copy`。

use crate::timing::kernels::{
    GdnCausalConvDecodeKernel, GdnCausalConvDecodeKernelConfig, GdnCausalConvDecodeKernelInput, GdnCausalConvDecodeSpec, GdnGatedRmsNormKernel, GdnGatedRmsNormKernelConfig, GdnGatedRmsNormKernelInput, GdnGatedRmsNormSpec, GdnRecurrentDecodeKernel, GdnRecurrentDecodeKernelConfig, GdnRecurrentDecodeKernelInput, GdnRecurrentDecodeSpec, IndexedRowCopyKernel, IndexedRowCopyKernelConfig, IndexedRowCopyKernelInput, IndexedRowCopySpec,
};
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::kda::ShortConvWeight;
use crate::unison::op::math::OpMath;
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames};
use crate::unison::op::compound::gdn_prefill::{GdnPrefillOp, GdnPrefillOpConfig, GdnPrefillOpInput};
use crate::timing::kernels::{GdnCausalConvPrefillKernelConfig, GdnCausalConvPrefillSpec, GdnChunkDeltaRuleKernelConfig, GdnChunkDeltaRuleKernelInput, GdnChunkDeltaRuleSpec};
use crate::timing::kernels::{GdnPrefillPostConvKernelConfig, GdnPrefillPostConvKernelInput, GdnPrefillPostConvSpec};
use crate::timing::kernels::{
    GdnRecurrentDecodeGatedNormKernel, GdnRecurrentDecodeGatedNormKernelConfig, GdnRecurrentDecodeGatedNormKernelInput, GdnRecurrentDecodeGatedNormSpec,
};
use crate::timing::{GdnCausalConvPrefillLog, LeafMetrics};

/// GDN 的头：key_heads 是 query/key 的头数，value_heads 是递推状态的头数（key_heads 按组重复）。
#[derive(Clone, Debug)]
pub struct GdnHeads {
    pub key_heads: Dim,
    pub value_heads: Dim,
    pub key_head_dim: Dim,
    pub value_head_dim: Dim,
}

impl GdnHeads {
    /// query 或 key 的一行宽度。
    pub fn key_width(&self) -> Dim {
        self.key_heads.clone() * self.key_head_dim.clone()
    }

    pub fn value_width(&self) -> Dim {
        self.value_heads.clone() * self.value_head_dim.clone()
    }

    /// 过 causal conv 的通道数：query、key、value。
    pub fn conv_channels(&self) -> Dim {
        2 * self.key_width() + self.value_width()
    }
}

/// 每请求的两份状态。
#[derive(Clone, Copy, Debug)]
pub struct GdnState {
    /// causal conv 的历史 [Requests, channels, kernel_size - 1]。
    pub conv: Tensor,
    /// 递推状态 [Requests, value_heads, key_head_dim, value_head_dim]。
    pub recurrent: Tensor,
}

/// 投机验证的 decode 发射：requests 个请求，每个固定跑 tokens_per_request 行（个别请求实际验证的行更少时也一样）。
#[derive(Clone, Debug)]
pub struct GdnVerifyLaunch {
    pub requests: RowCountSource,
    pub tokens_per_request: Dim,
}

/// L1 的 batch_size 从哪来、每请求几行：没有 verify 时输入的每一行是一个请求。
fn decode_launch(rows: RowCountSource, verify: Option<&GdnVerifyLaunch>) -> (RowCountSource, Option<Dim>) {
    match verify {
        Some(verify) => (verify.requests, Some(verify.tokens_per_request.clone())),
        None => (rows, None),
    }
}

/// prefill 请求的整段：causal conv、把 conv 输出整理成 query/key/value/beta/gate、chunk delta rule。qkv 是 [rows, conv_channels]，
/// 返回 [rows, value_width]。conv_runs_decode_rows：混合批次里 conv kernel 把 decode 请求的行也一起跑了（vLLM 的写法）。
/// 没有 prefill 请求时三个 slot 都是零。
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill(name: &str, qkv: Tensor, conv: &ShortConvWeight, beta_gate: Tensor, state: GdnState, heads: &GdnHeads, conv_kernel_size: Dim, conv_runs_decode_rows: bool) -> Tensor {
    let qkv_info = dsl::tensor_info(qkv);
    assert_eq!(qkv_info.last_fixed_dimension().get(), heads.conv_channels().get(), "{name}: 输入宽度应为 2·key + value");
    conv.check(name, &heads.conv_channels(), &conv_kernel_size);
    let dtype = qkv_info.dtype;
    let op_description = GdnPrefillOpDescription {
        config: GdnPrefillOpConfig {
            causal_conv: GdnCausalConvPrefillKernelConfig {
                backends: Vec::new(),
                gpu_name: dsl::gpu_name(),
                channels: heads.conv_channels(),
                kernel_size: conv_kernel_size,
                dtype,
                state_dtype: state.conv.dtype(),
                weight_dtype: conv.dtype_unless(dtype),
            },
            post_conv: GdnPrefillPostConvKernelConfig {
                backends: Vec::new(),
                gpu_name: dsl::gpu_name(),
                num_qk_heads: heads.key_heads.clone(),
                num_value_heads: heads.value_heads.clone(),
                key_head_dim: heads.key_head_dim.clone(),
                value_head_dim: heads.value_head_dim.clone(),
                dtype,
            },
            chunk_delta_rule: GdnChunkDeltaRuleKernelConfig {
                backends: Vec::new(),
                gpu_name: dsl::gpu_name(),
                num_key_heads: heads.key_heads.clone(),
                num_heads: heads.value_heads.clone(),
                key_head_dim: heads.key_head_dim.clone(),
                value_head_dim: heads.value_head_dim.clone(),
                dtype,
            },
        },
        conv_runs_decode_rows,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![qkv_info.shape[0].clone(), Extent::Fixed(heads.value_width())], dtype };
    dsl::record_op(name, Box::new(op_description), vec![qkv, conv.weight, beta_gate, state.conv, state.recurrent], vec![output], vec![state.conv, state.recurrent])[0]
}

/// decode 的 causal conv：每个请求一个 token（投机验证时见 [`GdnVerifyLaunch`]），原地更新 conv 历史。返回同形的 qkv，可能就是
/// 输入那块存储（[`ShortConvMath::decode_writes_input`](crate::unison::op::math::ShortConvMath::decode_writes_input)）。
pub fn gdn_causal_conv_decode(name: &str, qkv: Tensor, conv: &ShortConvWeight, conv_state: Tensor, kernel_size: Dim, verify: Option<&GdnVerifyLaunch>) -> Tensor {
    let info = dsl::tensor_info(qkv);
    conv.check(name, info.last_fixed_dimension(), &kernel_size);
    let (row_count_source, tokens_per_request) = decode_launch(info.row_count_source(), verify);
    let op_description = GdnCausalConvDecodeOpDescription {
        config: GdnCausalConvDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            channels: info.last_fixed_dimension().clone(),
            kernel_size,
            dtype: info.dtype,
            state_dtype: conv_state.dtype(),
            weight_dtype: conv.dtype_unless(info.dtype),
            tokens_per_request,
        },
        row_count_source,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: info.shape.clone(), dtype: info.dtype };
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::ShortConv(conv.math), vec![qkv, conv.weight, conv_state], vec![output], vec![conv_state])[0]
}

/// decode 的递推：qkv [rows, conv_channels] 每行一个请求（投机验证时见 [`GdnVerifyLaunch`]），原地更新递推状态，返回 [rows, value_width]。
pub fn gdn_recurrent_decode(name: &str, qkv: Tensor, beta_gate: Tensor, recurrent_state: Tensor, heads: &GdnHeads, verify: Option<&GdnVerifyLaunch>) -> Tensor {
    let info = dsl::tensor_info(qkv);
    let (row_count_source, tokens_per_request) = decode_launch(info.row_count_source(), verify);
    assert_eq!(info.last_fixed_dimension().get(), heads.conv_channels().get(), "{name}: 输入宽度应为 2·key + value");
    let op_description = GdnRecurrentDecodeOpDescription {
        config: GdnRecurrentDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qk_heads: heads.key_heads.clone(),
            num_value_heads: heads.value_heads.clone(),
            key_head_dim: heads.key_head_dim.clone(),
            value_head_dim: heads.value_head_dim.clone(),
            dtype: info.dtype,
            state_dtype: recurrent_state.dtype(),
            tokens_per_request,
        },
        row_count_source,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), Extent::Fixed(heads.value_width())], dtype: info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![qkv, beta_gate, recurrent_state], vec![output], vec![recurrent_state])[0]
}

/// 投机验证的递推和输出的门控 norm 合成一次发射：qkv 是 causal conv 的输出，output_gate 是 [rows, value_width]，norm_weight 是
/// [value_head_dim]。原地更新递推状态，返回门控后的 [rows, value_width]。
pub fn gdn_recurrent_decode_gated_norm(name: &str, qkv: Tensor, beta_gate: Tensor, output_gate: Tensor, norm_weight: Tensor, recurrent_state: Tensor,
    heads: &GdnHeads, verify: &GdnVerifyLaunch) -> Tensor {
    let info = dsl::tensor_info(qkv);
    assert_eq!(info.last_fixed_dimension().get(), heads.conv_channels().get(), "{name}: 输入宽度应为 2·key + value");
    dsl::expect_shape(name, output_gate, &[info.shape[0].clone(), Extent::Fixed(heads.value_width())]);
    let op_description = GdnRecurrentDecodeGatedNormOpDescription {
        config: GdnRecurrentDecodeGatedNormKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qk_heads: heads.key_heads.clone(),
            num_value_heads: heads.value_heads.clone(),
            key_head_dim: heads.key_head_dim.clone(),
            value_head_dim: heads.value_head_dim.clone(),
            dtype: info.dtype,
            state_dtype: recurrent_state.dtype(),
            tokens_per_request: verify.tokens_per_request.clone(),
        },
        requests: verify.requests,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), Extent::Fixed(heads.value_width())], dtype: info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![qkv, beta_gate, output_gate, norm_weight, recurrent_state], vec![output], vec![recurrent_state])[0]
}

/// 每个 value 头一行做 RMSNorm，再乘门。core_output 和 gate 是 [rows, value_width]，weight 是 [value_head_dim]，L1 的行数是 rows·value_heads。
pub fn gdn_gated_rms_norm(name: &str, core_output: Tensor, gate: Tensor, weight: Tensor) -> Tensor {
    let info = dsl::tensor_info(core_output);
    dsl::expect_shape(name, gate, &info.shape);
    let head_dim = dsl::tensor_info(weight).shape[0].fixed().clone();
    let op_description = GdnGatedRmsNormOpDescription {
        heads_per_row: info.last_fixed_dimension().get() / head_dim.get(),
        config: GdnGatedRmsNormKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden: head_dim, dtype: info.dtype },
        row_count_source: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: info.shape.clone(), dtype: info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![core_output, gate, weight], vec![output], vec![])[0]
}

/// 按下标搬行的结果写到哪里。
pub enum RowCopyOutput {
    /// 取出的行拼成新张量 [rows, …]。
    New,
    /// 原地写已有的张量。
    Into(Tensor),
}

/// 按下标整行搬：operation 是 L1 的 "gather"（取出请求状态）、"masked_zero"（按掩码清零）、"scatter"（写回）、
/// "index_select"（挑出 token 行）、"index_copy"（写回 token 行）。rows 是搬的行数。返回写的张量。
pub fn indexed_row_copy(name: &str, source: Tensor, rows: RowCountSource, operation: &str, output: RowCopyOutput) -> Tensor {
    let info = dsl::tensor_info(source);
    let row_elements = info.shape[1..].iter().map(|extent| extent.fixed().clone()).reduce(|product, extent| product * extent).expect("至少两维");
    let op_description = IndexedRowCopyOpDescription {
        config: IndexedRowCopyKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), row_elements, dtype: info.dtype, operation: operation.to_string() },
        row_count_source: rows,
    };
    match output {
        RowCopyOutput::New => {
            let shape = [Extent::BatchRows(rows)].into_iter().chain(info.shape[1..].iter().cloned()).collect();
            dsl::record_op(name, Box::new(op_description), vec![source], vec![NewOutput { name: format!("{name}.output"), shape, dtype: info.dtype }], vec![])[0]
        }
        RowCopyOutput::Into(destination) => {
            assert_eq!(dsl::tensor_info(destination).shape[1..], info.shape[1..], "{name}: 两边的行宽不同");
            dsl::record_op(name, Box::new(op_description), vec![source], vec![], vec![destination]);
            destination
        }
    }
}

struct GdnPrefillOpDescription {
    config: GdnPrefillOpConfig,
    conv_runs_decode_rows: bool,
}

impl OpDescription for GdnPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("gdn_prefill {:?} {:?} {:?} conv_runs_decode_rows={}", self.config.causal_conv, self.config.post_conv, self.config.chunk_delta_rule, self.conv_runs_decode_rows)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["qkv", "weight", "beta_gate", "conv_state", "recurrent_state"], writes: &["output", "conv_state", "recurrent_state"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.causal_conv.backends = backend_defaults.backends_for::<GdnCausalConvPrefillSpec>(call_name, config.causal_conv.compute_dtype())?;
        config.post_conv.backends = backend_defaults.backends_for::<GdnPrefillPostConvSpec>(call_name, config.post_conv.compute_dtype())?;
        config.chunk_delta_rule.backends = backend_defaults.backends_for::<GdnChunkDeltaRuleSpec>(call_name, config.chunk_delta_rule.compute_dtype())?;
        Ok(Box::new(BuiltGdnPrefillOp { op: GdnPrefillOp::build(name, config, bridge)?, conv_runs_decode_rows: self.conv_runs_decode_rows }))
    }
}

struct BuiltGdnPrefillOp {
    op: GdnPrefillOp,
    conv_runs_decode_rows: bool,
}

impl BuiltOp for BuiltGdnPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.op.compile(builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = GdnPrefillOpInput {
            sequence_lengths: batch.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).collect(),
            decode_rows: if self.conv_runs_decode_rows { batch.decode_request_count() } else { 0 },
        };
        if active {
            return self.op.eval(&input, evaluator);
        }
        // 三个 slot 的顺序和 Input 照 GdnPrefillOp::eval；没有 prefill 时它不记 decode 行。
        let num_tokens = input.sequence_lengths.iter().sum();
        let max_sequence_length = input.sequence_lengths.iter().copied().max().unwrap_or(0);
        let decode_rows = if num_tokens == 0 { 0 } else { input.decode_rows };
        evaluator.push(LeafMetrics::ZERO, || GdnCausalConvPrefillLog { sequence_lengths: input.sequence_lengths, decode_rows }.into());
        evaluator.push(LeafMetrics::ZERO, || GdnPrefillPostConvKernelInput { num_tokens }.into());
        evaluator.push(LeafMetrics::ZERO, || GdnChunkDeltaRuleKernelInput { num_tokens, max_sequence_length }.into());
    }
}

struct GdnCausalConvDecodeOpDescription {
    config: GdnCausalConvDecodeKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for GdnCausalConvDecodeOpDescription {
    fn fold_key(&self) -> String {
        format!("gdn_causal_conv_decode {:?} batch_size={:?}", self.config, self.row_count_source)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["qkv", "weight", "conv_state"], writes: &["output", "conv_state"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GdnCausalConvDecodeSpec>(call_name, config.compute_dtype())?;
        let kernel = GdnCausalConvDecodeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGdnCausalConvDecodeOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltGdnCausalConvDecodeOp {
    name: String,
    kernel: GdnCausalConvDecodeKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltGdnCausalConvDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, GdnCausalConvDecodeKernelInput { batch_size: rows }, active && rows > 0, evaluator);
    }
}

struct GdnRecurrentDecodeOpDescription {
    config: GdnRecurrentDecodeKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for GdnRecurrentDecodeOpDescription {
    fn fold_key(&self) -> String {
        format!("gdn_recurrent_decode {:?} batch_size={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GdnRecurrentDecodeSpec>(call_name, config.compute_dtype())?;
        let kernel = GdnRecurrentDecodeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGdnRecurrentDecodeOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltGdnRecurrentDecodeOp {
    name: String,
    kernel: GdnRecurrentDecodeKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltGdnRecurrentDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, GdnRecurrentDecodeKernelInput { batch_size: rows }, active, evaluator);
    }
}

struct GdnRecurrentDecodeGatedNormOpDescription {
    config: GdnRecurrentDecodeGatedNormKernelConfig,
    requests: RowCountSource,
}

impl OpDescription for GdnRecurrentDecodeGatedNormOpDescription {
    fn fold_key(&self) -> String {
        format!("gdn_recurrent_decode_gated_norm {:?} batch_size={:?}", self.config, self.requests)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GdnRecurrentDecodeGatedNormSpec>(call_name, config.compute_dtype())?;
        let kernel = GdnRecurrentDecodeGatedNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGdnRecurrentDecodeGatedNormOp { name, kernel, requests: self.requests }))
    }
}

struct BuiltGdnRecurrentDecodeGatedNormOp {
    name: String,
    kernel: GdnRecurrentDecodeGatedNormKernel,
    requests: RowCountSource,
}

impl BuiltOp for BuiltGdnRecurrentDecodeGatedNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, GdnRecurrentDecodeGatedNormKernelInput { batch_size: batch.resolve_row_count(self.requests) }, active, evaluator);
    }
}

struct GdnGatedRmsNormOpDescription {
    config: GdnGatedRmsNormKernelConfig,
    row_count_source: RowCountSource,
    heads_per_row: u32,
}

impl OpDescription for GdnGatedRmsNormOpDescription {
    fn fold_key(&self) -> String {
        format!("gdn_gated_rms_norm {:?} rows={:?} heads_per_row={:?}", self.config, self.row_count_source, self.heads_per_row)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<GdnGatedRmsNormSpec>(call_name, config.compute_dtype())?;
        let kernel = GdnGatedRmsNormKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltGdnGatedRmsNormOp { name, kernel, row_count_source: self.row_count_source, heads_per_row: self.heads_per_row }))
    }
}

struct BuiltGdnGatedRmsNormOp {
    name: String,
    kernel: GdnGatedRmsNormKernel,
    row_count_source: RowCountSource,
    heads_per_row: u32,
}

impl BuiltOp for BuiltGdnGatedRmsNormOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, GdnGatedRmsNormKernelInput { m: rows * self.heads_per_row }, active, evaluator);
    }
}

struct IndexedRowCopyOpDescription {
    config: IndexedRowCopyKernelConfig,
    row_count_source: RowCountSource,
}

impl OpDescription for IndexedRowCopyOpDescription {
    fn fold_key(&self) -> String {
        format!("indexed_row_copy {:?} num_rows={:?}", self.config, self.row_count_source)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<IndexedRowCopySpec>(call_name, config.compute_dtype())?;
        let kernel = IndexedRowCopyKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltIndexedRowCopyOp { name, kernel, row_count_source: self.row_count_source }))
    }
}

struct BuiltIndexedRowCopyOp {
    name: String,
    kernel: IndexedRowCopyKernel,
    row_count_source: RowCountSource,
}

impl BuiltOp for BuiltIndexedRowCopyOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let rows = batch.resolve_row_count(self.row_count_source);
        eval_atomic_op(&self.kernel, IndexedRowCopyKernelInput { num_rows: rows }, active, evaluator);
    }
}
