//! Gated DeltaNet 层的投机验证版本。整个 forward 在 [`batch::GDN`](super::batch::GDN) 批次上跑，按批次走三条路：
//! - 只有 verify 请求：一次 causal conv，加一次递推和输出 norm 合在一起的 kernel（形状不支持时走下一条的 verify 部分）；
//! - verify 和 prefill 混合：两类行各自挑出来算，结果按行写回；
//! - 只有 prefill：chunk delta rule。

use crate::arch::qwen4_exp_model_cfg::Qwen4ExpModelCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::unison::batch::RowCountSource;
use crate::unison::dsl::{self, Extent, Tensor};
use crate::unison::op::{self, GdnHeads, GdnState, GdnVerifyLaunch, GemmOutput, RowCopyOutput, ShortConvWeight};

use super::batch::{
    fused_verify, has_prefill_rows, only_unfused_verify, unfused_verify, verify_beside_prefill, PREFILL_BOUNDARIES, PREFILL_REQUESTS, PREFILL_ROWS, UNFUSED_VERIFY_REQUESTS,
    VERIFY_REQUESTS, VERIFY_ROWS,
};
use super::{linear_weight, ACTIVATION};

/// vLLM `MAX_FUSED_GDN_MTP_TOKENS`：融合 kernel 每请求最多几行。
const LONGEST_FUSED_VERIFY: u32 = 8;
/// 融合 kernel 实例化过的 value 头数 / key 头数。
const FUSED_VERIFY_HEAD_RATIOS: [u32; 5] = [1, 2, 3, 4, 8];
/// 序列边界是 int64。
const INDEX_BYTES: u32 = 8;

/// 只有 verify 请求的一步能不能用融合 kernel。
pub fn supports_fused_verify(model: &Qwen4ExpModelCfg, verify_width: u32) -> bool {
    verify_width <= LONGEST_FUSED_VERIFY && FUSED_VERIFY_HEAD_RATIOS.contains(&(model.gdn_value_heads / model.gdn_key_heads))
}

pub struct GatedDeltaNet {
    qkvz_proj: Tensor,
    beta_gate_proj: Tensor,
    out_proj: Tensor,
    output_norm: Tensor,
    conv: ShortConvWeight,
    heads: GdnHeads,
    state: GdnState,
    conv_kernel_size: Dim,
    verify_width: Dim,
}

impl GatedDeltaNet {
    pub fn new(layer: usize, model: &Qwen4ExpModelCfg, verify_width: u32) -> Self {
        assert_eq!(model.gdn_value_heads % model.gdn_key_heads, 0, "GDN 的 value 头数应是 key 头数的整数倍");
        let hidden = Dim::param("hidden", model.hidden);
        let heads = GdnHeads {
            key_heads: Dim::param("gdn_key_heads", model.gdn_key_heads),
            value_heads: Dim::param("gdn_value_heads", model.gdn_value_heads),
            key_head_dim: Dim::param("gdn_key_head_dim", model.gdn_key_head_dim),
            value_head_dim: Dim::param("gdn_value_head_dim", model.gdn_value_head_dim),
        };
        let weight = |name: &str, output_width: Dim, input_width: Dim| linear_weight(&format!("layers.{layer}.gdn.{name}"), output_width, input_width);
        let state = |name: &str, row: Vec<Dim>, dtype| {
            let shape = [Extent::BatchRows(RowCountSource::Requests)].into_iter().chain(row.into_iter().map(Extent::Fixed)).collect();
            dsl::request_state(&format!("layers.{layer}.gdn.{name}"), shape, dtype)
        };
        GatedDeltaNet {
            qkvz_proj: weight("qkvz_proj", heads.conv_channels() + heads.value_width(), hidden.clone()),
            beta_gate_proj: weight("ba_proj", 2 * heads.value_heads.clone(), hidden.clone()),
            out_proj: weight("out_proj", hidden, heads.value_width()),
            output_norm: dsl::parameter(&format!("layers.{layer}.gdn.output_norm.weight"), vec![heads.value_head_dim.clone()], ACTIVATION),
            state: GdnState {
                conv: state("conv_state", vec![heads.conv_channels(), (model.gdn_conv_kernel - 1).into()], ACTIVATION),
                recurrent: state("recurrent_state", vec![heads.value_heads.clone(), heads.key_head_dim.clone(), heads.value_head_dim.clone()], model.gdn_state_dtype),
            },
            conv: ShortConvWeight::declare(&format!("layers.{layer}.gdn"), heads.conv_channels(), model.gdn_conv_kernel.into(), ACTIVATION, None, true),
            heads,
            conv_kernel_size: model.gdn_conv_kernel.into(),
            verify_width: verify_width.into(),
        }
    }

    pub fn forward(&self, input: Tensor) -> Tensor {
        let value_width = self.heads.value_width();
        let value_bytes = value_width.clone() * ACTIVATION.size_bytes();
        let qkvz = op::gemm("gdn.qkvz_proj", input, self.qkvz_proj.transposed(), GemmOutput::New);
        dsl::define_parts(qkvz, &[("qkv", self.heads.conv_channels()), ("output_gate", value_width.clone())]);
        let beta_gate = op::gemm("gdn.ba_proj", input, self.beta_gate_proj.transposed(), GemmOutput::New);
        let core_output = op::elementwise_with_bytes("gdn.core_output_zero", &[], RowCountSource::PaddedTokens, 0.into(), value_bytes, value_width, ACTIVATION);

        // 投影在图里按补齐的行数跑，中间这段在图外按真实行数跑。
        let real_rows = |tensor: Tensor, name: &str| dsl::view_with_rows(tensor, RowCountSource::Tokens, &format!("gdn.real_{name}"));
        let (qkv, output_gate) = (real_rows(dsl::part(qkvz, "qkv"), "qkv"), real_rows(dsl::part(qkvz, "output_gate"), "output_gate"));
        let (beta_gate, core_output) = (real_rows(beta_gate, "beta_gate"), real_rows(core_output, "core_output"));
        dsl::define_parts(beta_gate, &[("beta", self.heads.value_heads.clone()), ("gate", self.heads.value_heads.clone())]);
        let fused = dsl::when(&fused_verify(), || self.fused_verify(qkv, beta_gate, output_gate));
        let unfused = dsl::when(&fused_verify().negated(), || self.separate_core(qkv, beta_gate, output_gate, core_output));
        let gated = dsl::select(&fused_verify(), fused, unfused, "gdn.gated_output");
        // 补齐的行在清零的 core_output 里保持 0。
        op::gemm("gdn.out_proj", dsl::view_with_rows(gated, RowCountSource::PaddedTokens, "gdn.padded_output"), self.out_proj.transposed(), GemmOutput::New)
    }

    fn verify_launch(&self, requests: RowCountSource) -> GdnVerifyLaunch {
        GdnVerifyLaunch { requests, tokens_per_request: self.verify_width.clone() }
    }

    fn fused_verify(&self, qkv: Tensor, beta_gate: Tensor, output_gate: Tensor) -> Tensor {
        let launch = self.verify_launch(VERIFY_REQUESTS);
        let convolved = op::gdn_causal_conv_decode("gdn.fused_verify.causal_conv", qkv, &self.conv, self.state.conv, self.conv_kernel_size.clone(), Some(&launch));
        op::gdn_recurrent_decode_gated_norm("gdn.fused_verify.recurrent_norm", convolved, beta_gate, output_gate, self.output_norm, self.state.recurrent, &self.heads, &launch)
    }

    /// verify 和 prefill 各自算 core，再一起过门控的 norm。
    fn separate_core(&self, qkv: Tensor, beta_gate: Tensor, output_gate: Tensor, core_output: Tensor) -> Tensor {
        let value_heads = self.heads.value_heads.clone();
        for name in ["beta", "gate"] {
            op::elementwise(&format!("gdn.ba_contiguous.{name}"), &[dsl::part(beta_gate, name)], vec![value_heads.clone()], ACTIVATION);
        }
        let (verify_qkv, verify_beta_gate) = self.rows_of_class("verify", VERIFY_ROWS, qkv, beta_gate);
        let (prefill_qkv, prefill_beta_gate) = self.rows_of_class("prefill", PREFILL_ROWS, qkv, beta_gate);
        let verified = dsl::when(&unfused_verify(), || self.verify(verify_qkv, verify_beta_gate));
        // 没有 prefill 时里面的三个 slot 自己写零。
        let prefilled = op::gdn_prefill("gdn.prefill", prefill_qkv, &self.conv, prefill_beta_gate, self.state, &self.heads, self.conv_kernel_size.clone(), false);
        dsl::when(&has_prefill_rows(), || self.prefill_glue(prefill_beta_gate));

        dsl::when(&verify_beside_prefill(), || {
            for (name, output, rows) in [("verify", verified, VERIFY_ROWS), ("prefill", prefilled, PREFILL_ROWS)] {
                op::indexed_row_copy(&format!("gdn.{name}_output_index_copy"), output, rows, "index_copy", RowCopyOutput::Into(core_output));
            }
        });
        dsl::when(&only_unfused_verify(), || op::elementwise("gdn.verify_output_copy", &[verified], vec![self.heads.value_width()], ACTIVATION));
        let output_gate = op::elementwise("gdn.output_gate_copy", &[output_gate], vec![self.heads.value_width()], ACTIVATION);
        op::gdn_gated_rms_norm("gdn.gated_norm", core_output, output_gate, self.output_norm)
    }

    /// 混合批次里按下标挑出一类请求的行；只有一类请求时就是全部行。
    fn rows_of_class(&self, class: &str, rows: RowCountSource, qkv: Tensor, beta_gate: Tensor) -> (Tensor, Tensor) {
        let mixed = verify_beside_prefill();
        let (selected_qkv, selected_beta_gate) = dsl::when(&mixed, || {
            let select = |name: &str, tensor: Tensor| op::indexed_row_copy(&format!("gdn.{class}_{name}_select"), tensor, rows, "index_select", RowCopyOutput::New);
            let qkv = select("qkv", qkv);
            let [beta, gate] = ["beta", "gate"].map(|part| select(part, dsl::part(beta_gate, part)));
            // beta 和 gate 之后一直成对读，看成一个打包张量。
            (qkv, op::viewed_as(&format!("gdn.{class}_beta_gate"), beta, vec![beta.shape()[0].clone(), Extent::Fixed(beta.last_dim() + gate.last_dim())], ACTIVATION))
        });
        let whole = |tensor: Tensor, name: &str| dsl::view_with_rows(tensor, rows, &format!("gdn.{class}_all_{name}"));
        let qkv = dsl::select(&mixed, selected_qkv, whole(qkv, "qkv"), &format!("gdn.{class}_qkv"));
        let beta_gate = dsl::select(&mixed, selected_beta_gate, whole(beta_gate, "beta_gate"), &format!("gdn.{class}_beta_gate_rows"));
        dsl::define_parts(beta_gate, &[("beta", self.heads.value_heads.clone()), ("gate", self.heads.value_heads.clone())]);
        (qkv, beta_gate)
    }

    /// causal conv；query、key、value 各抄成连续的再拼起来；递推。
    fn verify(&self, qkv: Tensor, beta_gate: Tensor) -> Tensor {
        let launch = self.verify_launch(UNFUSED_VERIFY_REQUESTS);
        let convolved = op::gdn_causal_conv_decode("gdn.verify.causal_conv", qkv, &self.conv, self.state.conv, self.conv_kernel_size.clone(), Some(&launch));
        dsl::define_parts(convolved, &[("query", self.heads.key_width()), ("key", self.heads.key_width()), ("value", self.heads.value_width())]);
        let parts = ["query", "key", "value"].map(|name| {
            let part = dsl::part(convolved, name);
            op::elementwise(&format!("gdn.verify.{name}_copy"), &[part], vec![part.last_dim()], ACTIVATION)
        });
        let packed = op::elementwise("gdn.verify.qkv_cat", &parts, vec![self.heads.conv_channels()], ACTIVATION);
        op::gdn_recurrent_decode("gdn.verify.recurrent", packed, beta_gate, self.state.recurrent, &self.heads, Some(&launch))
    }

    /// chunk delta rule 前后的零碎：递推状态取出、把新请求的清零、写回，序列边界转 dtype，gate 取指数。
    fn prefill_glue(&self, beta_gate: Tensor) {
        for (name, operation) in [("state_gather", "gather"), ("state_zero", "masked_zero"), ("state_scatter", "scatter")] {
            op::indexed_row_copy(&format!("gdn.{name}"), self.state.recurrent, PREFILL_REQUESTS, operation, RowCopyOutput::Into(self.state.recurrent));
        }
        op::elementwise_with_bytes("gdn.sequence_bounds_cast", &[], PREFILL_BOUNDARIES, INDEX_BYTES.into(), INDEX_BYTES.into(), 1.into(), DType::Fp32);
        let value_heads = self.heads.value_heads.clone();
        let gate_bytes = value_heads.clone() * DType::Fp32.size_bytes();
        op::elementwise_with_bytes("gdn.g_exp", &[dsl::part(beta_gate, "gate")], PREFILL_ROWS, gate_bytes.clone(), gate_bytes, value_heads, DType::Fp32);
    }
}
