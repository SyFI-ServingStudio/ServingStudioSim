//! KDA attention, for one TP rank's heads.

use crate::unison::model::kimi_k31::config::KimiK31ModelCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::{BatchPredicate, RowCountSource};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl::{self, Extent, Tensor};
use crate::unison::op::math::FUSED_RMS_NORM_GATED_EPS;
use crate::unison::op::{self, GdnVerifyLaunch, GemmOutput, KdaDecay, ShortConvWeight};

use super::batch::{PREFILL_REQUESTS, PREFILL_TOKENS};

/// Request state is priced in 4 KiB units, one unit per prefill request.
const STATE_UNIT_BYTES: u32 = 4096;

pub struct KdaAttentionBlock {
    in_proj: Tensor,
    f_b: Tensor,
    output_norm: Tensor,
    o_proj: Tensor,
    conv: ShortConvWeight,
    decay: KdaDecay,
    conv_state: Tensor,
    ssm_state: Tensor,
    heads: Dim,
    head_dim: Dim,
    conv_kernel_size: Dim,
    verify_width: u32,
}

impl KdaAttentionBlock {
    pub fn new(layer: usize, model: &KimiK31ModelCfg, tensor_parallel_size: &Dim, verify_width: u32, constants: &ConfigConstants) -> Self {
        let hidden = Dim::param("hidden", model.hidden);
        let heads = Dim::param("kda_heads", model.kda_num_heads) / tensor_parallel_size.clone();
        let head_dim = Dim::param("kda_head_dim", model.kda_head_dim);
        let conv_kernel_size = Dim::param("conv_kernel_size", model.conv_kernel_size);
        let value = heads.clone() * head_dim.clone();
        // q, k, v and output gate at heads·head_dim each, f_a's rank (= head_dim), one beta per head; vLLM pads to a multiple of 16.
        let in_proj_width = Dim::param("kda_in_proj_width", (4 * value.get() + head_dim.get() + heads.get()).div_ceil(16) * 16);
        KdaAttentionBlock {
            in_proj: dsl::parameter(&format!("layers.{layer}.kda.in_proj.weight"), vec![in_proj_width, hidden.clone()], DType::Mxfp8E4m3),
            f_b: dsl::parameter(&format!("layers.{layer}.kda.f_b.weight"), vec![value.clone(), head_dim.clone()], DType::Bf16),
            output_norm: dsl::parameter(&format!("layers.{layer}.kda.output_norm.weight"), vec![head_dim.clone()], DType::Bf16),
            o_proj: dsl::parameter(&format!("layers.{layer}.kda.o_proj.weight"), vec![hidden, value.clone()], DType::Mxfp8E4m3),
            // The engine's weight is fp32 (vLLM `models/kimi_k3/nvidia/kda.py`: `params_dtype=torch.float32`); the checkpoint's dtype is
            // unverified. In decode the convolution writes to a separate buffer (the same file passes `out`). Priced from the bf16-weight
            // rows, known to be low: GB200 has no fp32-weight rows (144 prefill and 13 decode specs, `vllm_triton`, 2304 channels).
            conv: ShortConvWeight::declare(&format!("layers.{layer}.kda"), 3 * value.clone(), conv_kernel_size.clone(), DType::Fp32, None, false)
                .priced_with_activation_dtype(),
            decay: KdaDecay::declare(&format!("layers.{layer}.kda"), heads.clone(), head_dim.clone(), constants),
            conv_state: dsl::request_state(&format!("layers.{layer}.kda.conv_state"),
                vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(3 * value), Extent::Fixed(conv_kernel_size.clone())], DType::Fp32),
            ssm_state: dsl::request_state(&format!("layers.{layer}.kda.ssm_state"),
                vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(heads.clone()), Extent::Fixed(head_dim.clone()), Extent::Fixed(head_dim.clone())], DType::Fp32),
            heads,
            head_dim,
            conv_kernel_size,
            verify_width,
        }
    }

    /// input: [PaddedTokens, hidden]. Returns an output with the same rows, not yet summed over TP.
    pub fn forward(&self, input: Tensor) -> Tensor {
        let value = self.heads.clone() * self.head_dim.clone();
        let projected = op::gemm_quantizing_input("kda.in_proj", input, self.in_proj);
        dsl::define_parts(projected, &[("qkv", 3 * value.clone()), ("output_gate", value.clone()), ("f_a", self.head_dim.clone()), ("beta", self.heads.clone())]);
        let beta = dsl::part(projected, "beta");
        let decay_gate = op::gemm("kda.f_b", dsl::part(projected, "f_a"), self.f_b.transposed(), GemmOutput::New);
        // Copies the per-head gate parameters to fp32 before the recurrence; both the read and the write are counted as fp32 rows.
        let decay_gate = op::elementwise_with_bytes("kda.glue_copy", &[decay_gate], RowCountSource::PaddedTokens, 4 * value.clone(), 4 * value.clone(), value.clone(), DType::Fp32);
        // Decode requests: varlen convolution and RecoverSSM verify.
        let convolved = op::gdn_causal_conv_decode("kda.conv_decode", dsl::part(projected, "qkv"), &self.conv, self.conv_state, self.conv_kernel_size.clone(),
            Some(&GdnVerifyLaunch { requests: RowCountSource::DecodeRequests, tokens_per_request: self.verify_width.into() }));
        let attended = op::kda_recoverssm_verify("kda.recoverssm_verify", convolved, beta, decay_gate, &self.decay, self.ssm_state, self.heads.clone(), self.head_dim.clone(), self.verify_width);
        // Prefill requests: packed convolution, state read and checkpoint write, chunked recurrence, results put back in their rows.
        dsl::when(&BatchPredicate::has_prefill(), || {
            op::short_conv_packed_prefill("kda.conv_prefill", dsl::part(projected, "qkv"), &self.conv, convolved, self.conv_kernel_size.clone());
            op::elementwise_with_bytes("kda.state_io", &[self.ssm_state], PREFILL_REQUESTS, STATE_UNIT_BYTES.into(), STATE_UNIT_BYTES.into(), (STATE_UNIT_BYTES / 4).into(), DType::Fp32);
            op::kda_packed_prefill("kda.chunk_prefill", convolved, beta, decay_gate, &self.decay, self.ssm_state, attended, self.heads.clone(), self.head_dim.clone());
            let prefill_rows = dsl::view_rows_after(attended, RowCountSource::DecodeRows, PREFILL_TOKENS, "kda.prefill_rows");
            op::elementwise("kda.prefill_glue", &[prefill_rows], vec![value.clone()], DType::Bf16);
        });
        let normed = op::sigmoid_gated_rms_norm("kda.gated_norm", attended, dsl::part(projected, "output_gate"), self.output_norm, Some(FUSED_RMS_NORM_GATED_EPS));
        op::gemm_quantizing_input("kda.o_proj", normed, self.o_proj)
    }
}
