//! The KDA (Kimi Delta Attention) sublayer, seen from one TP rank. Source: the vLLM fork's `glm5next/nvidia/kda.py`.

use crate::unison::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::contract::kv_layout::{KvElements, KvPrecision};
use crate::unison::batch::{BatchPredicate, IterationBatch, RowCountSource};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl::{self, Approximation, Extent, Tensor};
use crate::unison::op::math::FUSED_RMS_NORM_GATED_EPS;
use crate::unison::op::{self, GdnVerifyLaunch, GemmOutput, KdaDecay, ShortConvWeight, StateCopy};

/// vLLM gathers and scatters the recurrent state in units of 4096 bytes.
const STATE_TRANSFER_UNIT_BYTES: u32 = 4096;

/// How KDA runs in a speculative verify deployment; plain decoding does not set it ([`KdaAttentionBlock::new`]).
#[derive(Clone, Copy, Debug)]
pub struct KdaVerify {
    /// Rows per decode request: 1 + draft tokens.
    pub width: u32,
    pub method: KdaVerifyMethod,
    /// Dtype of the recurrent state in the request state pool.
    pub state_dtype: DType,
    /// The up-projections of the two gates, f_b and g_b, are one batched gemm.
    pub merged_gate_up: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KdaVerifyMethod {
    /// Stores a full state at every position; no commit.
    RecurrentPerPosition,
    /// Stores a correction per row; accepting needs a [`KdaAttentionBlock::commit`]. fused_conv: short conv and verify in one launch.
    RecoverSsm { fused_conv: bool },
}

/// The part of a speculative verify attention batch that has only the prefill requests ([`kda_verify_batch`]).
pub(super) const PREFILL_BATCH: &str = "prefill_requests";

/// Adds to a speculative verify attention batch the named batch of its prefill requests: prefill requests use the chunk kernel and decode
/// requests the verify kernel, each priced on its own requests.
pub fn kda_verify_batch(attention: IterationBatch) -> IterationBatch {
    let token_count = attention.prefill_token_count();
    let prefill = IterationBatch {
        token_count,
        padded_token_count: token_count,
        request_count: attention.prefill_chunk_pairs.len() as u32,
        prefill_chunk_pairs: attention.prefill_chunk_pairs.clone(),
        ..IterationBatch::default()
    };
    attention.with_named_batch(PREFILL_BATCH, prefill)
}

/// The [`PREFILL_BATCH`] rows of one rank's attention batch, which follow its decode rows. Call it on the attention batch.
pub(super) fn prefill_rows(value: Tensor, name: &str) -> Tensor {
    let after_decode = dsl::view_rows_after(value, RowCountSource::DecodeRows, RowCountSource::PrefillTokens, &format!("{name}.after_decode"));
    dsl::on_batch(PREFILL_BATCH, || dsl::view_leading_rows(after_decode, RowCountSource::Tokens, name))
}

/// The state one rank keeps for its own requests.
#[derive(Clone, Copy)]
struct KdaRequestStates {
    /// Recurrent state [Requests, heads, head_dim, head_dim].
    ssm: Tensor,
    /// Convolution window [Requests, 3·value_width, kernel_size - 1]; verify keeps width - 1 more rows, to step back to the accepted one.
    conv: Tensor,
    /// The per-row corrections (fp32) and key / gate that RecoverSSM verify stores and the commit reads.
    verify_cache: Option<[Tensor; 2]>,
}

impl KdaRequestStates {
    fn new(prefix: &str, model: &Glm53FlashModelCfg, num_heads: &Dim, verify: Option<KdaVerify>) -> Self {
        let head_dim = Dim::param("kda_head_dim", model.kda_head_dim);
        let conv_channels = 3 * (num_heads.clone() * head_dim.clone());
        let window = Dim::param("short_conv_kernel_size", model.short_conv_kernel_size) - 1;
        let window = match verify {
            None => window,
            Some(verify) => window + Dim::param("verify_width", verify.width) - 1,
        };
        let state = |name: &str, shape: Vec<Dim>, dtype: DType| {
            let shape = [Extent::BatchRows(RowCountSource::Requests)].into_iter().chain(shape.into_iter().map(Extent::Fixed)).collect();
            dsl::request_state(&format!("{prefix}.{name}"), shape, dtype)
        };
        KdaRequestStates {
            ssm: state("ssm_state", vec![num_heads.clone(), head_dim.clone(), head_dim.clone()], verify.map_or(DType::Fp32, |verify| verify.state_dtype)),
            conv: state("conv_state", vec![conv_channels, window], DType::Bf16),
            verify_cache: verify.filter(|verify| matches!(verify.method, KdaVerifyMethod::RecoverSsm { .. })).map(|verify| {
                let rows = |width: Dim| vec![num_heads.clone(), verify.width.into(), width];
                [state("verify_correction", rows(head_dim.clone()), DType::Fp32), state("verify_key_gate", rows(2 * head_dim.clone()), DType::Bf16)]
            }),
        }
    }
}

pub struct KdaAttentionBlock {
    in_proj: Tensor,
    f_b_proj: Tensor,
    g_b_proj: Tensor,
    o_proj: Tensor,
    /// Output norm weight [head_dim], shared by the heads.
    output_norm: Tensor,
    /// Short convolution of q‖k‖v. The checkpoint has three bf16 weights (q_conv1d, k_conv1d, v_conv1d); the engine joins them as fp32.
    conv: ShortConvWeight,
    decay: KdaDecay,
    /// The state this rank keeps: all heads even when the heads are split over a group of ranks ([`KdaAttentionBlock::sharing_requests`]).
    states: KdaRequestStates,
    /// The merged f_b ‖ g_b [2, value_width, gate_rank], used instead of f_b_proj and g_b_proj.
    gate_up_proj: Option<Tensor>,
    conv_kernel_size: Dim,
    verify: Option<KdaVerify>,
    /// The engine passes the strided q/k/v straight to FlashKDA (the deployment option `kda_qkv_copies` is off).
    strided_qkv: bool,
    num_heads: Dim,
    value_width: Dim,
    gate_rank: Dim,
}

impl KdaAttentionBlock {
    pub fn new(layer: usize, model: &Glm53FlashModelCfg, tensor_parallel_size: &Dim, strided_qkv: bool, constants: &ConfigConstants) -> Self {
        Self::with_verify(layer, model, tensor_parallel_size, None, strided_qkv, constants)
    }

    /// Several DP ranks form a group that splits the heads of all its requests (heads / group_size per rank). A request's state still
    /// belongs whole to its own rank, so the cache layout and the commit count all heads.
    pub fn sharing_requests(layer: usize, model: &Glm53FlashModelCfg, group_size: &Dim, verify: Option<KdaVerify>, strided_qkv: bool, constants: &ConfigConstants) -> Self {
        let prefix = format!("layers.{layer}.kda");
        let states = KdaRequestStates::new(&prefix, model, &Dim::param("kda_heads", model.kda_num_heads), verify);
        Self::assemble(&prefix, model, group_size, verify, states, strided_qkv, constants)
    }

    /// Unsplit-head weights for the same layer and request state: a whole-layer context-parallel segment runs all heads on one rank.
    pub fn whole_heads(&self, layer: usize, model: &Glm53FlashModelCfg, constants: &ConfigConstants) -> Self {
        Self::assemble(&format!("layers.{layer}.kda.whole_heads"), model, &Dim::lit(1), self.verify, self.states, self.strided_qkv, constants)
    }

    pub fn with_verify(layer: usize, model: &Glm53FlashModelCfg, tensor_parallel_size: &Dim, verify: Option<KdaVerify>, strided_qkv: bool, constants: &ConfigConstants) -> Self {
        let prefix = format!("layers.{layer}.kda");
        let states = KdaRequestStates::new(&prefix, model, &(Dim::param("kda_heads", model.kda_num_heads) / tensor_parallel_size.clone()), verify);
        Self::assemble(&prefix, model, tensor_parallel_size, verify, states, strided_qkv, constants)
    }

    fn assemble(prefix: &str, model: &Glm53FlashModelCfg, tensor_parallel_size: &Dim, verify: Option<KdaVerify>, states: KdaRequestStates,
        strided_qkv: bool, constants: &ConfigConstants) -> Self {
        assert!(model.kda_num_heads % tensor_parallel_size.get() == 0, "KDA 头数 {} 不能被 tp {} 整除", model.kda_num_heads, tensor_parallel_size.get());
        let hidden = Dim::param("hidden", model.hidden);
        // The heads are split by TP; head_dim and the gates' low rank (= head_dim) are not.
        let num_heads = Dim::param("kda_heads", model.kda_num_heads) / tensor_parallel_size.clone();
        let head_dim = Dim::param("kda_head_dim", model.kda_head_dim);
        let gate_rank = Dim::param("kda_gate_rank", model.kda_head_dim);
        let value_width = num_heads.clone() * head_dim.clone();
        let conv_channels = 3 * value_width.clone();
        let conv_kernel_size = Dim::param("short_conv_kernel_size", model.short_conv_kernel_size);
        let dtype = DType::Bf16;
        // One in_proj gives q‖k‖v, each head's beta and the two gates' low-rank inputs.
        let in_proj_width = conv_channels.clone() + num_heads.clone() + 2 * gate_rank.clone();
        KdaAttentionBlock {
            in_proj: dsl::parameter(&format!("{prefix}.in_proj.weight"), vec![in_proj_width, hidden.clone()], dtype),
            f_b_proj: dsl::parameter(&format!("{prefix}.f_b_proj.weight"), vec![value_width.clone(), gate_rank.clone()], dtype),
            g_b_proj: dsl::parameter(&format!("{prefix}.g_b_proj.weight"), vec![value_width.clone(), gate_rank.clone()], dtype),
            o_proj: dsl::parameter(&format!("{prefix}.o_proj.weight"), vec![hidden, value_width.clone()], dtype),
            output_norm: dsl::parameter(&format!("{prefix}.o_norm.weight"), vec![head_dim.clone()], dtype),
            conv: ShortConvWeight::declare(prefix, conv_channels, conv_kernel_size.clone(), DType::Fp32, Some(DType::Bf16), true),
            decay: KdaDecay::declare(prefix, num_heads.clone(), head_dim, constants),
            states,
            gate_up_proj: verify.filter(|verify| verify.merged_gate_up).map(|_| {
                dsl::parameter(&format!("{prefix}.gate_b_proj.weight"), vec![Dim::lit(2), value_width.clone(), gate_rank.clone()], dtype)
            }),
            conv_kernel_size,
            verify,
            strided_qkv,
            num_heads,
            value_width,
            gate_rank,
        }
    }

    /// Bytes of state one request keeps across iterations (recurrent state + convolution window), for the KV cache layout.
    pub fn state_bytes_per_request(&self) -> u64 {
        dsl::bytes_per_request(self.states.ssm) + dsl::bytes_per_request(self.states.conv)
            + self.states.verify_cache.iter().flatten().map(|&cache| dsl::bytes_per_request(cache)).sum::<u64>()
    }

    /// How many times a request holds [`Self::state_bytes_per_request`]: one per position under per-position verify.
    pub fn states_per_request(&self) -> u32 {
        self.verify.filter(|verify| verify.method == KdaVerifyMethod::RecurrentPerPosition).map_or(1, |verify| verify.width)
    }

    /// Each request's recurrent state, all heads.
    pub fn ssm_state(&self) -> Tensor {
        self.states.ssm
    }

    /// Storage precision of each part of the state, for the KV cache layout.
    pub fn state_precision(&self) -> KvPrecision {
        let elements = |state: Tensor| KvElements::of(dsl::tensor_info(state).dtype);
        let mut tensors = vec![("ssm state", elements(self.states.ssm)), ("conv window", elements(self.states.conv))];
        if let Some([correction, key_gate]) = self.states.verify_cache {
            tensors.extend([("verify correction", elements(correction)), ("verify key/gate", elements(key_gate))]);
        }
        KvPrecision::mixed(&tensors)
    }

    /// The heads are split over a group of ranks while each request's state belongs whole to one of them.
    fn shares_requests(&self) -> bool {
        dsl::tensor_info(self.states.ssm).shape[1].fixed().get() != self.num_heads.get()
    }

    /// (recurrent state, convolution window) of the heads this rank computes, for the current batch's requests. When a request's state is
    /// whole on its own rank and the heads are split over a group, this is a slice; moving the slices to the ranks is not priced.
    fn head_states(&self) -> (Tensor, Tensor) {
        let KdaRequestStates { ssm, conv, .. } = self.states;
        let (ssm_info, conv_info) = (dsl::tensor_info(ssm), dsl::tensor_info(conv));
        if !self.shares_requests() {
            return (ssm, conv);
        }
        let (mut ssm_shape, mut conv_shape) = (ssm_info.shape, conv_info.shape);
        ssm_shape[0] = Extent::BatchRows(ssm_shape[0].row_count_source());
        conv_shape[0] = Extent::BatchRows(conv_shape[0].row_count_source());
        ssm_shape[1] = Extent::Fixed(self.num_heads.clone());
        conv_shape[1] = Extent::Fixed(3 * self.value_width.clone());
        let slice = Approximation::Undefined("this rank's heads of the request state; how the slices reach the ranks is not recorded");
        (op::approximate_view("kda.ssm_state_heads", ssm, ssm_shape, ssm_info.dtype, slice), op::approximate_view("kda.conv_state_heads", conv, conv_shape, conv_info.dtype, slice))
    }

    /// Segments of whole-layer context parallelism (the batch has only this rank's segments, all prefill), with all heads on this rank.
    /// Chunk prefill runs three times: outputs from a zero state, the segments' state maps, and the correction once the earlier segments'
    /// states are known.
    pub fn forward_segments(&self, hidden: Tensor) -> Tensor {
        self.verify.expect("整层 context parallel 只有投机验证的部署有");
        self.forward_with(hidden, &["kda.chunk_prefill_map", "kda.chunk_prefill_correction"])
    }

    /// hidden: [Tokens, hidden] (real rows). Returns o_proj's partial sum [Tokens, hidden].
    pub fn forward(&self, hidden: Tensor) -> Tensor {
        self.forward_with(hidden, &[])
    }

    /// extra_chunk_passes: more passes at the same shape after the chunk prefill.
    fn forward_with(&self, hidden: Tensor, extra_chunk_passes: &[&str]) -> Tensor {
        let projected = op::gemm("kda.in_proj", hidden, self.in_proj.transposed(), GemmOutput::New);
        dsl::define_parts(projected, &[
            ("qkv", 3 * self.value_width.clone()),
            ("beta", self.num_heads.clone()),
            ("f_a", self.gate_rank.clone()),
            ("g_a", self.gate_rank.clone()),
        ]);
        if let Some(verify) = self.verify {
            return self.verify_forward(projected, verify, extra_chunk_passes);
        }
        let (ssm_state, conv_state) = self.head_states();
        let forget_gate = op::gemm("kda.f_b_proj", dsl::part(projected, "f_a"), self.f_b_proj.transposed(), GemmOutput::New);
        let output_gate = op::gemm("kda.g_b_proj", dsl::part(projected, "g_a"), self.g_b_proj.transposed(), GemmOutput::New);
        let convolved = op::short_conv("kda.short_conv", dsl::part(projected, "qkv"), &self.conv, conv_state);
        dsl::define_parts(convolved, &[("query", self.value_width.clone()), ("key", self.value_width.clone()), ("value", self.value_width.clone())]);
        let (query, key, value) = (dsl::part(convolved, "query"), dsl::part(convolved, "key"), dsl::part(convolved, "value"));
        let beta_logits = dsl::part(projected, "beta");

        // An iteration with prefill uses the chunk kernel, which also handles the decode sequences, with a state gather before and a
        // scatter after; a pure decode iteration uses the recurrent kernel. If the chunk kernel does not take beta logits, a sigmoid comes
        // first (its slot always exists; the chunk kernel's backend decides at compile time whether it is priced).
        let has_prefill = BatchPredicate::has_prefill();
        let prefill_output = dsl::when(&has_prefill, || {
            let beta = op::kda_beta_sigmoid("kda.prefill_glue", beta_logits, "kda.chunk_prefill", query);
            op::copy_request_state("kda.state_gather", ssm_state, StateCopy::Gather, STATE_TRANSFER_UNIT_BYTES);
            op::kda_chunk_prefill("kda.chunk_prefill", query, key, value, beta, forget_gate, &self.decay, ssm_state, self.strided_qkv)
        });
        let decode_output = dsl::when(&has_prefill.negated(), || {
            op::kda_recurrent_decode("kda.recurrent_decode", query, key, value, beta_logits, forget_gate, &self.decay, ssm_state, 1)
        });
        dsl::when(&has_prefill, || op::copy_request_state("kda.state_scatter", ssm_state, StateCopy::Scatter, STATE_TRANSFER_UNIT_BYTES));
        let attended = dsl::select(&has_prefill, prefill_output, decode_output, "kda.core_output");

        let gated = op::sigmoid_gated_rms_norm("kda.gated_norm", attended, output_gate, self.output_norm, Some(FUSED_RMS_NORM_GATED_EPS));
        op::gemm("kda.o_proj", gated, self.o_proj.transposed(), GemmOutput::New)
    }

    /// Speculative verify: prefill requests use the chunk kernel ([`PREFILL_BATCH`]), decode requests the verify kernel at width rows each;
    /// the launches are separate and a mixed batch runs both.
    fn verify_forward(&self, projected: Tensor, verify: KdaVerify, extra_chunk_passes: &[&str]) -> Tensor {
        let (forget_gate, output_gate) = match self.gate_up_proj {
            Some(weight) => {
                // f_a and g_a are adjacent in in_proj's output, so one batched gemm expands both low-rank inputs.
                dsl::define_parts(projected, &[("qkv", 3 * self.value_width.clone()), ("beta", self.num_heads.clone()), ("gate_a", 2 * self.gate_rank.clone())]);
                let gates = op::dsa::batched_gemm("kda.gate_b_proj", dsl::part(projected, "gate_a"), weight);
                dsl::define_parts(gates, &[("forget", self.value_width.clone()), ("output", self.value_width.clone())]);
                (dsl::part(gates, "forget"), dsl::part(gates, "output"))
            }
            None => (
                op::gemm("kda.f_b_proj", dsl::part(projected, "f_a"), self.f_b_proj.transposed(), GemmOutput::New),
                op::gemm("kda.g_b_proj", dsl::part(projected, "g_a"), self.g_b_proj.transposed(), GemmOutput::New),
            ),
        };
        let (qkv, beta_logits) = (dsl::part(projected, "qkv"), dsl::part(projected, "beta"));
        let split = |convolved: Tensor| {
            let width = &self.value_width;
            dsl::define_parts(convolved, &[("query", width.clone()), ("key", width.clone()), ("value", width.clone())]);
            (dsl::part(convolved, "query"), dsl::part(convolved, "key"), dsl::part(convolved, "value"))
        };
        let (ssm_state, conv_state) = self.head_states();
        let has_prefill = BatchPredicate::has_prefill();
        let prefill = |value: Tensor, name: &str| if self.shares_requests() {
            // Gathered rows are ordered by rank, and each rank has decode rows and prefill rows, so the prefill rows are not contiguous.
            dsl::on_batch(PREFILL_BATCH, || dsl::view_with_rows(value, RowCountSource::Tokens, name))
        } else {
            prefill_rows(value, name)
        };
        let (prefill_qkv, prefill_beta, prefill_forget) = (prefill(qkv, "kda.prefill_qkv"), prefill(beta_logits, "kda.prefill_beta"), prefill(forget_gate, "kda.prefill_forget"));
        let prefill_output = dsl::on_batch(PREFILL_BATCH, || dsl::when(&has_prefill, || {
            let (qkv, beta_logits, forget_gate) = (prefill_qkv, prefill_beta, prefill_forget);
            let (ssm_state, _) = self.head_states();
            let convolved = dsl::uninitialized_activation("kda.prefill_convolved", qkv.shape(), qkv.dtype(), false);
            op::short_conv_packed_prefill("kda.short_conv_prefill", qkv, &self.conv, convolved, self.conv_kernel_size.clone());
            let (query, key, value) = split(convolved);
            let beta = op::kda_beta_sigmoid("kda.prefill_glue", beta_logits, "kda.chunk_prefill", query);
            op::copy_request_state("kda.state_gather", ssm_state, StateCopy::Gather, STATE_TRANSFER_UNIT_BYTES);
            let output = op::kda_chunk_prefill("kda.chunk_prefill", query, key, value, beta, forget_gate, &self.decay, ssm_state, self.strided_qkv);
            for pass in extra_chunk_passes {
                op::kda_chunk_prefill(pass, query, key, value, beta, forget_gate, &self.decay, ssm_state, self.strided_qkv);
            }
            op::copy_request_state("kda.state_scatter", ssm_state, StateCopy::Scatter, STATE_TRANSFER_UNIT_BYTES);
            output
        }));
        // Read below with the whole batch's rows, of which only the prefill rows have values.
        let prefill_output = dsl::view_with_rows(prefill_output, RowCountSource::Tokens, "kda.prefill_output");
        let conv_decode = || op::gdn_causal_conv_decode("kda.short_conv_decode", qkv, &self.conv, conv_state, self.conv_kernel_size.clone(),
            Some(&GdnVerifyLaunch { requests: RowCountSource::DecodeRequests, tokens_per_request: verify.width.into() }));
        let decode_output = dsl::variant("kda.verify", verify.method, [
            (KdaVerifyMethod::RecurrentPerPosition, &|| {
                let (query, key, value) = split(conv_decode());
                op::kda_recurrent_decode("kda.recurrent_decode", query, key, value, beta_logits, forget_gate, &self.decay, ssm_state, verify.width)
            }),
            (KdaVerifyMethod::RecoverSsm { fused_conv: false }, &|| op::kda_recoverssm_verify("kda.recoverssm_verify", conv_decode(), beta_logits, forget_gate,
                &self.decay, ssm_state, self.num_heads.clone(), ssm_state.last_dim(), verify.width)),
            (KdaVerifyMethod::RecoverSsm { fused_conv: true }, &|| op::kda_recoverssm_conv_verify("kda.recoverssm_conv_verify", qkv, beta_logits, forget_gate,
                &self.decay, ssm_state, &self.conv, conv_state, verify.width)),
        ]);
        // In a mixed batch the prefill rows and decode rows each take their own output; the join launches no kernel.
        let attended = dsl::select(&has_prefill, prefill_output, decode_output, "kda.core_output");
        let gated = op::sigmoid_gated_rms_norm("kda.gated_norm", attended, output_gate, self.output_norm, Some(FUSED_RMS_NORM_GATED_EPS));
        op::gemm("kda.o_proj", gated, self.o_proj.transposed(), GemmOutput::New)
    }

    /// Folds the accepted rows into the state after RecoverSSM verify; `layers` are the layers of one KV cache group, in one launch.
    pub fn commit(name: &str, layers: &[&KdaAttentionBlock]) {
        let verify = layers[0].verify.expect("只有投机验证要提交");
        let states: Vec<Tensor> = layers.iter().map(|layer| layer.states.ssm).collect();
        op::kda_recoverssm_commit(name, &states, layers[0].states.conv.dtype(), verify.width);
    }
}
