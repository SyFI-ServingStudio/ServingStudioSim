//! The core of Gated DeltaNet → prefill is the composite L2 op `GdnPrefillOp` (three slots: causal conv, rearranging its output, chunk
//! delta rule), or L1 `gdn_prefill_conv_prep` and `gdn_chunk_delta_rule` where the first two are one launch; decode's causal conv and single-step recurrence → L1 `gdn_causal_conv_decode`, `gdn_recurrent_decode`; per-head gated
//! output norm → `gdn_gated_rms_norm`; for verify, recurrence and output norm in one launch → `gdn_recurrent_decode_gated_norm`; taking
//! out, zeroing and writing back per-request recurrent state, and selecting and writing back token rows → `indexed_row_copy`.

use kernel::kernels::{
    GdnCausalConvDecodeKernelConfig, GdnCausalConvDecodeKernelInput, GdnCausalConvDecodeSpec, GdnGatedRmsNormKernelConfig, GdnGatedRmsNormKernelInput, GdnGatedRmsNormSpec, GdnRecurrentDecodeKernelConfig, GdnRecurrentDecodeKernelInput, GdnRecurrentDecodeSpec, IndexedRowCopyKernelConfig, IndexedRowCopyKernelInput, IndexedRowCopySpec,
};
use kernel::bridge::DType;
use kernel::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, KernelConfig, PerfApiBridge};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::kda::ShortConvWeight;
use language::math::OpMath;
use crate::{BuiltOp, OpDescription, OperandNames, OpLaunches, SingleKernelOp};
use crate::compound::gdn_prefill::{causal_conv_inputs, GdnPrefillOp, GdnPrefillOpConfig, GdnPrefillOpInput};
use kernel::kernels::{GdnCausalConvPrefillKernelConfig, GdnCausalConvPrefillSpec, GdnChunkDeltaRuleKernelConfig, GdnChunkDeltaRuleKernelInput, GdnChunkDeltaRuleSpec};
use kernel::kernels::{GdnPrefillConvPrepKernelConfig, GdnPrefillConvPrepKernelInput, GdnPrefillConvPrepSpec};
use kernel::kernels::{GdnPrefillPostConvKernelConfig, GdnPrefillPostConvKernelInput, GdnPrefillPostConvSpec};
use kernel::kernels::{
    GdnRecurrentDecodeGatedNormKernelConfig, GdnRecurrentDecodeGatedNormKernelInput, GdnRecurrentDecodeGatedNormSpec,
};
use kernel::{GdnCausalConvPrefillLog, LeafMetrics};

/// GDN heads: key_heads for query/key, value_heads for the recurrent state (key_heads repeated by group).
#[derive(Clone, Debug)]
pub struct GdnHeads {
    pub key_heads: Dim,
    pub value_heads: Dim,
    pub key_head_dim: Dim,
    pub value_head_dim: Dim,
}

impl GdnHeads {
    /// Width of one query or key row.
    pub fn key_width(&self) -> Dim {
        self.key_heads.clone() * self.key_head_dim.clone()
    }

    pub fn value_width(&self) -> Dim {
        self.value_heads.clone() * self.value_head_dim.clone()
    }

    /// Channels through the causal conv: query, key, value.
    pub fn conv_channels(&self) -> Dim {
        2 * self.key_width() + self.value_width()
    }
}

/// The two states of each request.
#[derive(Clone, Copy, Debug)]
pub struct GdnState {
    /// Causal conv history [Requests, channels, kernel_size - 1].
    pub conv: Tensor,
    /// Recurrent state [Requests, value_heads, key_head_dim, value_head_dim].
    pub recurrent: Tensor,
}

/// A decode launch for verify: requests requests, each always running tokens_per_request rows (even when some verify fewer).
#[derive(Clone, Debug)]
pub struct GdnVerifyLaunch {
    pub requests: RowCountSource,
    pub tokens_per_request: Dim,
}

/// Where L1's batch_size comes from, and rows per request: without verify every input row is one request.
fn decode_launch(rows: RowCountSource, verify: Option<&GdnVerifyLaunch>) -> (RowCountSource, Option<Dim>) {
    match verify {
        Some(verify) => (verify.requests, Some(verify.tokens_per_request.clone())),
        None => (rows, None),
    }
}

/// The whole prefill part: causal conv, rearranging its output into query/key/value/beta/gate, chunk delta rule. qkv is [rows,
/// conv_channels]; returns [rows, value_width]. conv_runs_decode_rows: in a mixed batch the conv kernel also runs the decode requests' rows
/// (as in vLLM). Without prefill requests all three slots are zero.
#[allow(clippy::too_many_arguments)]
pub fn gdn_prefill(name: &str, qkv: Tensor, conv: &ShortConvWeight, beta_gate: Tensor, state: GdnState, heads: &GdnHeads, conv_kernel_size: Dim, conv_runs_decode_rows: bool) -> Tensor {
    let qkv_info = dsl::tensor_info(qkv);
    assert_eq!(qkv_info.last_fixed_dimension().get(), heads.conv_channels().get(), "{name}: input width should be 2·key + value");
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

/// Prefill's causal conv and the preparation of its output in one launch, updating the conv history in place. qkv is [rows,
/// conv_channels]; returns the normalized query, key and value, packed like qkv, and [rows, 2·value_heads] beta and decay in FP32.
pub fn gdn_prefill_conv_prep(name: &str, qkv: Tensor, conv: &ShortConvWeight, beta_gate: Tensor, conv_state: Tensor, heads: &GdnHeads, kernel_size: Dim) -> (Tensor, Tensor) {
    let info = dsl::tensor_info(qkv);
    assert_eq!(info.last_fixed_dimension().get(), heads.conv_channels().get(), "{name}: input width should be 2·key + value");
    assert_eq!(heads.key_head_dim.get(), heads.value_head_dim.get(), "{name}: the kernel has one head dim");
    assert_eq!(kernel_size.get(), 4, "{name}: the kernel's filter is 4 wide");
    conv.check(name, &heads.conv_channels(), &kernel_size);
    let op_description = GdnPrefillConvPrep {
        config: GdnPrefillConvPrepKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_qk_heads: heads.key_heads.clone(),
            num_value_heads: heads.value_heads.clone(),
            head_dim: heads.key_head_dim.clone(),
            dtype: info.dtype,
        },
    };
    let outputs = vec![
        NewOutput { name: format!("{name}.qkv"), shape: info.shape.clone(), dtype: info.dtype },
        NewOutput { name: format!("{name}.beta_decay"), shape: vec![info.shape[0].clone(), Extent::Fixed(2 * heads.value_heads.clone())], dtype: DType::Fp32 },
    ];
    let outputs = dsl::record_op(name, Box::new(op_description), vec![qkv, conv.weight, beta_gate, conv_state], outputs, vec![conv_state]);
    (outputs[0], outputs[1])
}

/// Prefill's chunk delta rule over what [`gdn_prefill_conv_prep`] returns, updating the recurrent state in place. Returns [rows,
/// value_width].
pub fn gdn_chunk_delta_rule(name: &str, qkv: Tensor, beta_decay: Tensor, recurrent_state: Tensor, heads: &GdnHeads) -> Tensor {
    let info = dsl::tensor_info(qkv);
    assert_eq!(info.last_fixed_dimension().get(), heads.conv_channels().get(), "{name}: input width should be 2·key + value");
    let op_description = GdnChunkDeltaRule {
        config: GdnChunkDeltaRuleKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_key_heads: heads.key_heads.clone(),
            num_heads: heads.value_heads.clone(),
            key_head_dim: heads.key_head_dim.clone(),
            value_head_dim: heads.value_head_dim.clone(),
            dtype: info.dtype,
        },
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), Extent::Fixed(heads.value_width())], dtype: info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![qkv, beta_decay, recurrent_state], vec![output], vec![recurrent_state])[0]
}

/// Decode's causal conv: one token per request (for verify see [`GdnVerifyLaunch`]), updating the conv history in place. Returns a qkv of
/// the same shape, possibly in the input's storage
/// ([`ShortConvMath::decode_writes_input`](language::math::ShortConvMath::decode_writes_input)).
pub fn gdn_causal_conv_decode(name: &str, qkv: Tensor, conv: &ShortConvWeight, conv_state: Tensor, kernel_size: Dim, verify: Option<&GdnVerifyLaunch>) -> Tensor {
    let info = dsl::tensor_info(qkv);
    conv.check(name, info.last_fixed_dimension(), &kernel_size);
    let (row_count_source, tokens_per_request) = decode_launch(info.row_count_source(), verify);
    let op_description = GdnCausalConvDecode {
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

/// Decode's recurrence: each row of qkv [rows, conv_channels] is one request (for verify see [`GdnVerifyLaunch`]). Updates the recurrent
/// state in place; returns [rows, value_width].
pub fn gdn_recurrent_decode(name: &str, qkv: Tensor, beta_gate: Tensor, recurrent_state: Tensor, heads: &GdnHeads, verify: Option<&GdnVerifyLaunch>) -> Tensor {
    let info = dsl::tensor_info(qkv);
    let (row_count_source, tokens_per_request) = decode_launch(info.row_count_source(), verify);
    assert_eq!(info.last_fixed_dimension().get(), heads.conv_channels().get(), "{name}: input width should be 2·key + value");
    let op_description = GdnRecurrentDecode {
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

/// For verify, the recurrence and the gated output norm in one launch: qkv is the causal conv's output, output_gate is [rows, value_width],
/// norm_weight is [value_head_dim]. Updates the recurrent state in place; returns the gated [rows, value_width].
pub fn gdn_recurrent_decode_gated_norm(name: &str, qkv: Tensor, beta_gate: Tensor, output_gate: Tensor, norm_weight: Tensor, recurrent_state: Tensor,
    heads: &GdnHeads, verify: &GdnVerifyLaunch) -> Tensor {
    let info = dsl::tensor_info(qkv);
    assert_eq!(info.last_fixed_dimension().get(), heads.conv_channels().get(), "{name}: input width should be 2·key + value");
    dsl::expect_shape(name, output_gate, &[info.shape[0].clone(), Extent::Fixed(heads.value_width())]);
    let op_description = GdnRecurrentDecodeGatedNorm {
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

/// RMSNorm on each value head's row, then the gate. core_output and gate are [rows, value_width], weight is [value_head_dim]; L1 counts
/// rows·value_heads rows.
pub fn gdn_gated_rms_norm(name: &str, core_output: Tensor, gate: Tensor, weight: Tensor) -> Tensor {
    let info = dsl::tensor_info(core_output);
    dsl::expect_shape(name, gate, &info.shape);
    let head_dim = dsl::tensor_info(weight).shape[0].fixed().clone();
    let op_description = GdnGatedRmsNorm {
        heads_per_row: info.last_fixed_dimension().get() / head_dim.get(),
        config: GdnGatedRmsNormKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), hidden: head_dim, dtype: info.dtype },
        row_count_source: info.row_count_source(),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: info.shape.clone(), dtype: info.dtype };
    dsl::record_op(name, Box::new(op_description), vec![core_output, gate, weight], vec![output], vec![])[0]
}

/// Where copying rows by index writes its result.
pub enum RowCopyOutput {
    /// The rows taken out form a new tensor [rows, …].
    New,
    /// Writes an existing tensor in place.
    Into(Tensor),
}

/// Copies whole rows by index: operation is L1's "gather" (take out request state), "masked_zero" (zero by mask), "scatter" (write back),
/// "index_select" (select token rows) or "index_copy" (write token rows back). rows is the number of rows copied. Returns the written
/// tensor.
pub fn indexed_row_copy(name: &str, source: Tensor, rows: RowCountSource, operation: &str, output: RowCopyOutput) -> Tensor {
    let info = dsl::tensor_info(source);
    let row_elements = info.shape[1..].iter().map(|extent| extent.fixed().clone()).reduce(|product, extent| product * extent).expect("at least two dimensions");
    let op_description = IndexedRowCopy {
        config: IndexedRowCopyKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), row_elements, dtype: info.dtype, operation: operation.to_string() },
        row_count_source: rows,
    };
    match output {
        RowCopyOutput::New => {
            let shape = [Extent::BatchRows(rows)].into_iter().chain(info.shape[1..].iter().cloned()).collect();
            dsl::record_op(name, Box::new(op_description), vec![source], vec![NewOutput { name: format!("{name}.output"), shape, dtype: info.dtype }], vec![])[0]
        }
        RowCopyOutput::Into(destination) => {
            assert_eq!(dsl::tensor_info(destination).shape[1..], info.shape[1..], "{name}: source and destination rows have different widths");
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

impl BuiltGdnPrefillOp {
    fn input(&self, batch: &IterationBatch) -> GdnPrefillOpInput {
        GdnPrefillOpInput {
            sequence_lengths: batch.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).collect(),
            decode_rows: if self.conv_runs_decode_rows { batch.decode_request_count() } else { 0 },
        }
    }
}

impl BuiltOp for BuiltGdnPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        self.op.compile(builder)
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = self.input(batch);
        if active {
            return self.op.eval(&input, evaluator);
        }
        // The three slots' order and Inputs follow GdnPrefillOp::eval; without prefill it records no decode rows.
        let num_tokens = input.sequence_lengths.iter().sum();
        let max_sequence_length = input.sequence_lengths.iter().copied().max().unwrap_or(0);
        let decode_rows = if num_tokens == 0 { 0 } else { input.decode_rows };
        evaluator.push(LeafMetrics::ZERO, || GdnCausalConvPrefillLog { sequence_lengths: input.sequence_lengths, decode_rows }.into());
        evaluator.push(LeafMetrics::ZERO, || GdnPrefillPostConvKernelInput { num_tokens }.into());
        evaluator.push(LeafMetrics::ZERO, || GdnChunkDeltaRuleKernelInput { num_tokens, max_sequence_length }.into());
    }
    fn launches_slot(&self, batch: &IterationBatch, _slot: usize) -> bool {
        batch.prefill_token_count() > 0
    }
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<OpLaunches> {
        let input = self.input(batch);
        (slot == 0).then(|| OpLaunches::of(causal_conv_inputs(&input.sequence_lengths, input.decode_rows)))
    }
}

#[derive(Clone, Debug)]
struct GdnPrefillConvPrep {
    config: GdnPrefillConvPrepKernelConfig,
}

impl SingleKernelOp for GdnPrefillConvPrep {
    type Spec = GdnPrefillConvPrepSpec;

    fn config(&self) -> &GdnPrefillConvPrepKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GdnPrefillConvPrepKernelInput {
        GdnPrefillConvPrepKernelInput { num_tokens: batch.prefill_token_count(), num_sequences: batch.prefill_chunk_pairs.len() as u32 }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        batch.prefill_token_count() > 0
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["qkv", "weight", "beta_gate", "conv_state"], writes: &["qkv", "beta_decay", "conv_state"] }
    }
}

#[derive(Clone, Debug)]
struct GdnChunkDeltaRule {
    config: GdnChunkDeltaRuleKernelConfig,
}

impl SingleKernelOp for GdnChunkDeltaRule {
    type Spec = GdnChunkDeltaRuleSpec;

    fn config(&self) -> &GdnChunkDeltaRuleKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GdnChunkDeltaRuleKernelInput {
        let max_sequence_length = batch.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).max().unwrap_or(0);
        GdnChunkDeltaRuleKernelInput { num_tokens: batch.prefill_token_count(), max_sequence_length }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        batch.prefill_token_count() > 0
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["qkv", "beta_decay", "recurrent_state"], writes: &["output", "recurrent_state"] }
    }
}

#[derive(Clone, Debug)]
struct GdnCausalConvDecode {
    config: GdnCausalConvDecodeKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for GdnCausalConvDecode {
    type Spec = GdnCausalConvDecodeSpec;

    fn config(&self) -> &GdnCausalConvDecodeKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GdnCausalConvDecodeKernelInput {
        let rows = batch.resolve_row_count(self.row_count_source);
        GdnCausalConvDecodeKernelInput { batch_size: rows }
    }
    fn launches(&self, batch: &IterationBatch) -> bool {
        batch.resolve_row_count(self.row_count_source) > 0
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["qkv", "weight", "conv_state"], writes: &["output", "conv_state"] }
    }
}

#[derive(Clone, Debug)]
struct GdnRecurrentDecode {
    config: GdnRecurrentDecodeKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for GdnRecurrentDecode {
    type Spec = GdnRecurrentDecodeSpec;

    fn config(&self) -> &GdnRecurrentDecodeKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GdnRecurrentDecodeKernelInput {
        let rows = batch.resolve_row_count(self.row_count_source);
        GdnRecurrentDecodeKernelInput { batch_size: rows }
    }
}

#[derive(Clone, Debug)]
struct GdnRecurrentDecodeGatedNorm {
    config: GdnRecurrentDecodeGatedNormKernelConfig,
    requests: RowCountSource,
}

impl SingleKernelOp for GdnRecurrentDecodeGatedNorm {
    type Spec = GdnRecurrentDecodeGatedNormSpec;

    fn config(&self) -> &GdnRecurrentDecodeGatedNormKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GdnRecurrentDecodeGatedNormKernelInput {
        GdnRecurrentDecodeGatedNormKernelInput { batch_size: batch.resolve_row_count(self.requests) }
    }
}

#[derive(Clone, Debug)]
struct GdnGatedRmsNorm {
    config: GdnGatedRmsNormKernelConfig,
    row_count_source: RowCountSource,
    heads_per_row: u32,
}

impl SingleKernelOp for GdnGatedRmsNorm {
    type Spec = GdnGatedRmsNormSpec;

    fn config(&self) -> &GdnGatedRmsNormKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> GdnGatedRmsNormKernelInput {
        let rows = batch.resolve_row_count(self.row_count_source);
        GdnGatedRmsNormKernelInput { m: rows * self.heads_per_row }
    }
}

#[derive(Clone, Debug)]
struct IndexedRowCopy {
    config: IndexedRowCopyKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for IndexedRowCopy {
    type Spec = IndexedRowCopySpec;

    fn config(&self) -> &IndexedRowCopyKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> IndexedRowCopyKernelInput {
        let rows = batch.resolve_row_count(self.row_count_source);
        IndexedRowCopyKernelInput { num_rows: rows }
    }
}

