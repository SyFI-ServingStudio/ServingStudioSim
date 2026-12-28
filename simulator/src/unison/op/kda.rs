//! The core kernels of Kimi Delta Attention → L1 `gdn_causal_conv_prefill` + `gdn_causal_conv_decode` (short convolution),
//! `kda_chunk_prefill`, `kda_recurrent_decode`.

use crate::timing::kernels::gdn_causal_conv_prefill::launches_per_sequence;
use crate::timing::kernels::kda_chunk_prefill::takes_beta_logits;
use crate::timing::kernels::{
    GdnCausalConvDecodeKernel, GdnCausalConvDecodeKernelConfig, GdnCausalConvDecodeKernelInput, GdnCausalConvPrefillKernel,
    GdnCausalConvPrefillKernelConfig, GdnCausalConvPrefillKernelInput, KdaChunkPrefillKernel, KdaChunkPrefillKernelConfig,
    KdaChunkPrefillKernelInput, KdaRecurrentDecodeKernel, KdaRecurrentDecodeKernelConfig, KdaRecurrentDecodeKernelInput,
    KernelConfig,
};
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, ElementwiseSpec, GdnCausalConvDecodeSpec, GdnCausalConvPrefillSpec,
    KdaChunkPrefillSpec, KdaRecurrentDecodeSpec,
};
use crate::timing::bridge::DType;
use crate::timing::{BackendDefaults, BuildError, CostNode, CostTreeBuilder, Dim, Evaluator, GdnCausalConvPrefillLog, LeafMetrics, PerfApiBridge, Probe};
use crate::unison::batch::{IterationBatch, RowCountSource};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl::{self, Extent, NewOutput, Tensor};
use crate::unison::op::math::{OpMath, ShortConvMath};
use crate::unison::op::{eval_atomic_op, BuiltOp, OpDescription, OperandNames, SlotLaunches};
use crate::unison::op::workspace::{Workspace, WorkspaceQuery};

/// (heads, head_dim) from the KDA recurrent state [rows, heads, head_dim, head_dim]. The KDA kernel configs take them from here
/// because query / key / value are flat [Tokens, heads·head_dim], whose width does not give the two factors.
pub(crate) fn state_heads(name: &str, state: Tensor) -> (Dim, Dim) {
    let shape = state.shape();
    assert_eq!(shape.len(), 4, "{name}: the recurrent state must be [rows, heads, head_dim, head_dim], got {shape:?}");
    let (num_heads, head_dim) = (shape[1].fixed().clone(), shape[2].fixed().clone());
    assert_eq!(shape[3].fixed(), &head_dim, "{name}: the recurrent state's last two dimensions must be equal (head_dim × head_dim), got {shape:?}");
    (num_heads, head_dim)
}

/// q / k / v (and gate, if given) are heads·head_dim wide; beta is heads wide.
pub(crate) fn check_core_inputs(name: &str, operands: &[Tensor], beta: Tensor, num_heads: &Dim, head_dim: &Dim) {
    let width = num_heads.get() * head_dim.get();
    for &operand in operands {
        assert_eq!(operand.last_dim().get(), width, "{name}: {} must be heads·head_dim = {width} wide", dsl::tensor_info(operand).name);
    }
    assert_eq!(&beta.last_dim(), num_heads, "{name}: {} must be heads wide", dsl::tensor_info(beta).name);
}

/// The short convolution's weight [channels, kernel_size]: depthwise, no bias. The q, k and v convolutions are concatenated by channel.
#[derive(Clone, Copy, Debug)]
pub struct ShortConvWeight {
    pub weight: Tensor,
    pub math: ShortConvMath,
    /// See [`Self::priced_with_activation_dtype`].
    price_as_activation_dtype: bool,
}

impl ShortConvWeight {
    /// Declares `{prefix}.conv1d.weight`. See [`dsl::parameter_converted_from`] for checkpoint_dtype, [`ShortConvMath`] for
    /// decode_writes_input.
    pub fn declare(prefix: &str, channels: Dim, kernel_size: Dim, dtype: DType, checkpoint_dtype: Option<DType>, decode_writes_input: bool) -> Self {
        ShortConvWeight {
            weight: dsl::parameter_converted_from(&format!("{prefix}.conv1d.weight"), vec![channels, kernel_size], dtype, checkpoint_dtype),
            math: ShortConvMath { activation: "silu", new_request_state: 0.0, decode_writes_input },
            price_as_activation_dtype: false,
        }
    }

    /// Known to be low: queries rows whose weight has the activation dtype. For models whose fp32-weight rows are not all measured.
    pub fn priced_with_activation_dtype(self) -> Self {
        ShortConvWeight { price_as_activation_dtype: true, ..self }
    }

    /// The weight dtype used for pricing; None when it equals the activation's (the convention of L1's `weight_dtype`).
    pub(super) fn dtype_unless(&self, activation_dtype: DType) -> Option<DType> {
        Some(self.weight.dtype()).filter(|&dtype| dtype != activation_dtype && !self.price_as_activation_dtype)
    }

    pub(super) fn check(&self, name: &str, channels: &Dim, kernel_size: &Dim) {
        let shape: Vec<u32> = self.weight.shape().iter().map(|extent| extent.fixed().get()).collect();
        assert_eq!(shape, [channels.get(), kernel_size.get()], "{name}: the convolution weight must be [channels, kernel_size]");
    }
}

/// KDA's forget-gate parameters, all fp32: a_log [heads], dt_bias [heads·head_dim].
#[derive(Clone, Copy, Debug)]
pub struct KdaDecay {
    pub a_log: Tensor,
    pub dt_bias: Tensor,
    pub gate_lower_bound: Option<f64>,
}

impl KdaDecay {
    pub fn declare(prefix: &str, num_heads: Dim, head_dim: Dim, constants: &ConfigConstants) -> Self {
        KdaDecay {
            a_log: dsl::parameter(&format!("{prefix}.A_log"), vec![num_heads.clone()], DType::Fp32),
            dt_bias: dsl::parameter(&format!("{prefix}.dt_bias"), vec![num_heads * head_dim], DType::Fp32),
            gate_lower_bound: constants.kda_gate_lower_bound,
        }
    }

    pub(super) fn check(&self, name: &str, num_heads: &Dim, head_dim: &Dim) {
        assert_eq!((self.a_log.last_dim().get(), self.dt_bias.last_dim().get()), (num_heads.get(), num_heads.get() * head_dim.get()), "{name}: A_log must be [heads] and dt_bias [heads·head_dim]");
    }

    pub(super) fn math(&self) -> OpMath {
        OpMath::Kda { gate_lower_bound: self.gate_lower_bound }
    }
}

/// Causal short convolution (vLLM's causal_conv1d): reads input [Tokens, channels] and each request's convolution window conv_state
/// [Requests, channels, kernel_size - 1], updates the window in place, and returns the convolved [Tokens, channels].
///
/// One call has two slots, prefill and decode, launched as vLLM dispatches them:
/// - prefill backend launches per sequence (`launches_per_sequence`): the prefill slot sums one launch per prefill sequence, decode
///   adds one;
/// - otherwise one varlen prefill launch also handles the iteration's decode rows, and decode launches only in decode-only iterations.
///
/// When decode launches, the returned tensor may share the input's storage ([`ShortConvMath::decode_writes_input`]).
pub fn short_conv(name: &str, input: Tensor, conv: &ShortConvWeight, conv_state: Tensor) -> Tensor {
    let input_info = dsl::tensor_info(input);
    let convolution_state_info = dsl::tensor_info(conv_state);
    let channels = input_info.last_fixed_dimension().clone();
    assert_eq!(convolution_state_info.shape[1].fixed(), &channels, "{name}: the convolution window's channel count differs from the input's");
    let kernel_size = convolution_state_info.shape[2].fixed().clone() + 1;
    conv.check(name, &channels, &kernel_size);
    let op_description = ShortConvOpDescription {
        prefill: GdnCausalConvPrefillKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            channels: channels.clone(),
            kernel_size: kernel_size.clone(),
            dtype: input_info.dtype,
            state_dtype: convolution_state_info.dtype,
            weight_dtype: conv.dtype_unless(input_info.dtype),
        },
        decode: GdnCausalConvDecodeKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            channels,
            kernel_size,
            dtype: input_info.dtype,
            state_dtype: convolution_state_info.dtype,
            weight_dtype: conv.dtype_unless(input_info.dtype),
            tokens_per_request: None,
        },
    };
    let output = NewOutput { name: format!("{name}.output"), shape: input_info.shape.clone(), dtype: input_info.dtype };
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::ShortConv(conv.math), vec![input, conv.weight, conv_state], vec![output], vec![conv_state])[0]
}

/// The beta sigmoid before chunk prefill (elementwise byte placeholder): beta_logits [rows, heads] → beta [rows, heads] fp32. It
/// does not launch when the chunk kernel's backend takes beta logits. Recording does not know the backend, so the slot always
/// exists; the build checks the candidate backends of `chunk_prefill_call` (the preset's override by slot name, else the
/// deployment's `BackendDefaults`). If they take logits, the slot compiles to `Scale{0}` (like `dsl::include_cost_if(false, …)`);
/// if they disagree, the build fails. `chunk_prefill_query` is the chunk kernel's query; its dtype is that kernel's compute dtype.
pub fn kda_beta_sigmoid(name: &str, beta_logits: Tensor, chunk_prefill_call: &str, chunk_prefill_query: Tensor) -> Tensor {
    let beta_logits_info = dsl::tensor_info(beta_logits);
    let heads = beta_logits_info.last_fixed_dimension().clone();
    let output_dtype = DType::Fp32;
    let op_description = KdaBetaSigmoidOpDescription {
        config: ElementwiseKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            input_bytes_per_token: heads.clone() * beta_logits_info.dtype.size_bytes(),
            output_bytes_per_token: heads.clone() * output_dtype.size_bytes(),
        },
        row_count_source: beta_logits_info.row_count_source(),
        chunk_prefill_call: chunk_prefill_call.to_string(),
        chunk_prefill_dtype: dsl::tensor_info(chunk_prefill_query).dtype,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: vec![beta_logits_info.shape[0].clone(), Extent::Fixed(heads)], dtype: output_dtype };
    dsl::record_op_with_math(name, Box::new(op_description), OpMath::Sigmoid, vec![beta_logits], vec![output], vec![])[0]
}

/// KDA in chunk form, for iterations with prefill; the launch also handles their decode sequences. Reads query/key/value
/// [Tokens, heads·head_dim], beta [Tokens, heads], gate (the logits before the forget gate) and each request's recurrent state
/// [Requests, heads, head_dim, head_dim], which it updates in place and which gives heads and head_dim. Returns [Tokens, heads·head_dim].
/// strided_qkv: the engine passes the convolution output's row-strided q/k/v straight to FlashKDA instead of copying each to be contiguous;
/// only `flashkda` rows depend on it.
#[allow(clippy::too_many_arguments)]
pub fn kda_chunk_prefill(name: &str, query: Tensor, key: Tensor, value: Tensor, beta: Tensor, gate: Tensor, decay: &KdaDecay, state: Tensor, strided_qkv: bool) -> Tensor {
    let (num_heads, head_dim) = state_heads(name, state);
    decay.check(name, &num_heads, &head_dim);
    check_core_inputs(name, &[query, key, value], beta, &num_heads, &head_dim);
    let query_info = dsl::tensor_info(query);
    let config = KdaChunkPrefillKernelConfig {
        backends: Vec::new(),
        gpu_name: dsl::gpu_name(),
        num_heads,
        head_dim,
        dtype: query_info.dtype,
        many_decodes: true,
        strided_qkv,
    };
    let output = NewOutput { name: format!("{name}.output"), shape: query_info.shape.clone(), dtype: query_info.dtype };
    let reads = vec![query, key, value, beta, gate, decay.a_log, decay.dt_bias, state];
    dsl::record_op_with_math(name, Box::new(KdaChunkPrefillOpDescription { config }), decay.math(), reads, vec![output], vec![state])[0]
}

/// KDA in recurrent form: rows_per_request steps per decode request, with the reads and writes of [`kda_chunk_prefill`]. 1 is plain decode.
/// Speculative verify has more than 1 and stores the state after every step, so it needs no commit. Writes zero without decode requests.
#[allow(clippy::too_many_arguments)]
pub fn kda_recurrent_decode(name: &str, query: Tensor, key: Tensor, value: Tensor, beta: Tensor, gate: Tensor, decay: &KdaDecay, state: Tensor, rows_per_request: u32) -> Tensor {
    let (num_heads, head_dim) = state_heads(name, state);
    decay.check(name, &num_heads, &head_dim);
    check_core_inputs(name, &[query, key, value], beta, &num_heads, &head_dim);
    let query_info = dsl::tensor_info(query);
    let config = KdaRecurrentDecodeKernelConfig {
        backends: Vec::new(),
        gpu_name: dsl::gpu_name(),
        num_heads,
        head_dim,
        dtype: query_info.dtype,
        state_dtype: dsl::tensor_info(state).dtype,
        tokens_per_request: (rows_per_request > 1).then(|| rows_per_request.into()),
    };
    let output = NewOutput { name: format!("{name}.output"), shape: query_info.shape.clone(), dtype: query_info.dtype };
    let reads = vec![query, key, value, beta, gate, decay.a_log, decay.dt_bias, state];
    dsl::record_op_with_math(name, Box::new(KdaRecurrentDecodeOpDescription { config }), decay.math(), reads, vec![output], vec![state])[0]
}

/// The iteration's prefill sequence lengths (tokens each prefill request appends).
fn prefill_lengths(batch: &IterationBatch) -> Vec<u32> {
    batch.prefill_chunk_pairs.iter().map(|&(_, appended_tokens)| appended_tokens).collect()
}

fn decode_count(batch: &IterationBatch) -> u32 {
    batch.decode_request_count()
}

/// Whether the short convolution's decode kernel launches on its own: a varlen prefill launch also handles the decode rows.
fn decode_runs(batch: &IterationBatch, prefill_per_sequence: bool) -> bool {
    decode_count(batch) > 0 && (prefill_per_sequence || batch.prefill_chunk_pairs.is_empty())
}

struct KdaBetaSigmoidOpDescription {
    config: ElementwiseKernelConfig,
    row_count_source: RowCountSource,
    /// The chunk prefill call that decides whether this kernel launches (its call name, without a layer index), and its compute dtype.
    chunk_prefill_call: String,
    chunk_prefill_dtype: DType,
}

impl OpDescription for KdaBetaSigmoidOpDescription {
    fn approximation(&self) -> Option<dsl::Approximation> {
        Some(dsl::ONLY_BYTES_KNOWN)
    }
    fn fold_key(&self) -> String {
        format!("kda_beta_sigmoid {:?} num_tokens={:?} chunk_prefill={} {:?}", self.config, self.row_count_source, self.chunk_prefill_call, self.chunk_prefill_dtype)
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<ElementwiseSpec>(call_name, config.compute_dtype())?;
        let kernel = ElementwiseKernel::build(name.clone(), config, bridge)?;
        // The chunk prefill slot has this slot's model prefix. Backends in `Kernel::build`'s order: preset override, then
        // deployment default.
        let model_prefix = name.strip_suffix(call_name).expect("the slot name must end with the call name");
        let chunk_prefill_slot = format!("{model_prefix}{}", self.chunk_prefill_call);
        let chunk_prefill_backends = match bridge.backend_override_for(&chunk_prefill_slot) {
            Some(backends) => backends,
            None => backend_defaults.backends_for::<KdaChunkPrefillSpec>(&self.chunk_prefill_call, Some(self.chunk_prefill_dtype))?,
        };
        let takes_logits = chunk_prefill_backends.first().is_some_and(|backend| takes_beta_logits(backend));
        if chunk_prefill_backends.iter().any(|backend| takes_beta_logits(backend) != takes_logits) {
            return Err(BuildError::MixedBackendProperty {
                kind: "kda_chunk_prefill",
                role: chunk_prefill_slot,
                backends: chunk_prefill_backends,
                property: "they take beta logits",
            });
        }
        Ok(Box::new(BuiltKdaBetaSigmoidOp { name, kernel, row_count_source: self.row_count_source, counted: !takes_logits }))
    }
}

struct BuiltKdaBetaSigmoidOp {
    name: String,
    kernel: ElementwiseKernel,
    row_count_source: RowCountSource,
    /// False when the chunk kernel does the sigmoid itself: the slot is still created and evaluated, but compiles to `Scale{0}`.
    counted: bool,
}

impl BuiltOp for BuiltKdaBetaSigmoidOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let leaf = builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config());
        if self.counted { leaf } else { CostNode::Scale { n: 0, child: Box::new(leaf) } }
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        eval_atomic_op(&self.kernel, ElementwiseKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }, active, evaluator);
    }
    fn launches_slot(&self, _batch: &IterationBatch, _slot: usize) -> bool {
        self.counted
    }
    fn forwards_input(&self) -> bool {
        !self.counted
    }
}

struct ShortConvOpDescription {
    prefill: GdnCausalConvPrefillKernelConfig,
    decode: GdnCausalConvDecodeKernelConfig,
}

impl OpDescription for ShortConvOpDescription {
    fn fold_key(&self) -> String {
        format!("short_conv {:?} {:?}", self.prefill, self.decode)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["input", "weight", "conv_state"], writes: &["output", "conv_state"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let prefill_name = format!("{name}.prefill");
        let decode_name = format!("{name}.decode");
        let mut prefill_config = self.prefill.clone();
        prefill_config.backends = backend_defaults.backends_for::<GdnCausalConvPrefillSpec>(call_name, prefill_config.compute_dtype())?;
        let mut decode_config = self.decode.clone();
        decode_config.backends = backend_defaults.backends_for::<GdnCausalConvDecodeSpec>(call_name, decode_config.compute_dtype())?;
        let prefill_kernel = GdnCausalConvPrefillKernel::build(prefill_name.clone(), prefill_config, bridge)?;
        let decode_kernel = GdnCausalConvDecodeKernel::build(decode_name.clone(), decode_config, bridge)?;
        // The candidate backends after overrides decide how prefill launches; a disagreement is an error.
        let backends = prefill_kernel.config.backends().to_vec();
        let per_sequence = launches_per_sequence(backends[0]);
        if backends.iter().any(|backend| launches_per_sequence(backend) != per_sequence) {
            return Err(BuildError::MixedBackendProperty {
                kind: "gdn_causal_conv_prefill",
                role: prefill_name,
                backends,
                property: "they launch once per sequence",
            });
        }
        Ok(Box::new(BuiltShortConvOp { prefill_name, prefill_kernel, decode_name, decode_kernel, per_sequence }))
    }
}

struct BuiltShortConvOp {
    prefill_name: String,
    prefill_kernel: GdnCausalConvPrefillKernel,
    decode_name: String,
    decode_kernel: GdnCausalConvDecodeKernel,
    per_sequence: bool,
}

impl BuiltOp for BuiltShortConvOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            builder.leaf(self.prefill_name.clone(), self.prefill_kernel.kind(), self.prefill_kernel.describe_config()),
            builder.leaf(self.decode_name.clone(), self.decode_kernel.kind(), self.decode_kernel.describe_config()),
        ])
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let prefill_sequence_lengths = prefill_lengths(batch);
        let has_prefill = !prefill_sequence_lengths.is_empty();
        let decode_request_count = decode_count(batch);
        if self.per_sequence {
            let mut metrics = LeafMetrics::ZERO;
            if active {
                for &sequence_length in &prefill_sequence_lengths {
                    metrics.add_fanin(self.prefill_kernel.eval(&GdnCausalConvPrefillKernelInput { batch_size: 1, sequence_length }));
                }
            }
            evaluator.push(metrics, || GdnCausalConvPrefillLog { sequence_lengths: prefill_sequence_lengths.clone(), decode_rows: 0 }.into());
        } else {
            let input = GdnCausalConvPrefillKernelInput { batch_size: 1, sequence_length: batch.token_count };
            eval_atomic_op(&self.prefill_kernel, input, active && has_prefill, evaluator);
        }
        let decode_active = active && decode_runs(batch, self.per_sequence);
        eval_atomic_op(&self.decode_kernel, GdnCausalConvDecodeKernelInput { batch_size: decode_request_count }, decode_active, evaluator);
    }
    fn launches_slot(&self, batch: &IterationBatch, slot: usize) -> bool {
        match slot {
            0 => !batch.prefill_chunk_pairs.is_empty(),
            _ => decode_runs(batch, self.per_sequence),
        }
    }
    /// A per-sequence prefill slot launches once per prefill sequence; otherwise it is one varlen launch that includes the decode rows.
    fn slot_launches(&self, batch: &IterationBatch, slot: usize) -> Option<SlotLaunches> {
        (slot == 0 && self.per_sequence).then(|| SlotLaunches {
            inputs: prefill_lengths(batch).into_iter().map(|sequence_length| GdnCausalConvPrefillKernelInput { batch_size: 1, sequence_length }.into()).collect(),
            repeat: 1,
            restricted_backends: Vec::new(),
        })
    }
    /// Decode: vLLM `model_executor/layers/mamba/ops/causal_conv1d.py`, `causal_conv1d_update` updates in place.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (query.slot == 1 && query.backend == "vllm_triton").then(Vec::new)
    }
}

struct KdaChunkPrefillOpDescription {
    config: KdaChunkPrefillKernelConfig,
}

impl OpDescription for KdaChunkPrefillOpDescription {
    fn fold_key(&self) -> String {
        format!("kda_chunk_prefill {:?}", self.config)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["query", "key", "value", "beta", "gate", "a_log", "dt_bias", "state"], writes: &["output", "state"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<KdaChunkPrefillSpec>(call_name, config.compute_dtype())?;
        let kernel = KdaChunkPrefillKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltKdaChunkPrefillOp { name, kernel }))
    }
}

struct BuiltKdaChunkPrefillOp {
    name: String,
    kernel: KdaChunkPrefillKernel,
}

impl BuiltOp for BuiltKdaChunkPrefillOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let input = KdaChunkPrefillKernelInput {
            num_tokens: batch.token_count,
            max_sequence_length: prefill_lengths(batch).into_iter().max().unwrap_or(0),
            num_decode_sequences: decode_count(batch),
        };
        eval_atomic_op(&self.kernel, input, active, evaluator);
    }
}

struct KdaRecurrentDecodeOpDescription {
    config: KdaRecurrentDecodeKernelConfig,
}

impl OpDescription for KdaRecurrentDecodeOpDescription {
    fn fold_key(&self) -> String {
        format!("kda_recurrent_decode {:?}", self.config)
    }
    fn operand_names(&self) -> OperandNames {
        OperandNames { reads: &["query", "key", "value", "beta", "gate", "a_log", "dt_bias", "state"], writes: &["output", "state"] }
    }
    fn build(&self, name: String, call_name: &str, backend_defaults: &BackendDefaults, bridge: &PerfApiBridge) -> Result<Box<dyn BuiltOp>, BuildError> {
        let mut config = self.config.clone();
        config.backends = backend_defaults.backends_for::<KdaRecurrentDecodeSpec>(call_name, config.compute_dtype())?;
        let kernel = KdaRecurrentDecodeKernel::build(name.clone(), config, bridge)?;
        Ok(Box::new(BuiltKdaRecurrentDecodeOp { name, kernel }))
    }
}

struct BuiltKdaRecurrentDecodeOp {
    name: String,
    kernel: KdaRecurrentDecodeKernel,
}

impl BuiltOp for BuiltKdaRecurrentDecodeOp {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        builder.leaf(self.name.clone(), self.kernel.kind(), self.kernel.describe_config())
    }
    fn eval(&self, batch: &IterationBatch, active: bool, evaluator: &mut Evaluator) {
        let batch_size = decode_count(batch);
        eval_atomic_op(&self.kernel, KdaRecurrentDecodeKernelInput { batch_size }, active && batch_size > 0, evaluator);
    }
    /// vLLM `models/glm5next/nvidia/ops/third_party/kda/kernels.py`: the state is updated in place, the output is the caller's.
    fn workspace(&self, query: &WorkspaceQuery) -> Option<Vec<Workspace>> {
        (query.backend == "vllm_triton").then(Vec::new)
    }
}
