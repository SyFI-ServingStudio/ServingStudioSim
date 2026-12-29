//! Gated DeltaNet layer with speculative verify, run on the [`batch::GDN`](super::batch::GDN) batch along one of three paths:
//! - only verify: one causal conv, then the recurrence and output norm in one kernel (unsupported shapes take the next path's verify part);
//! - verify and prefill mixed: each class's rows are selected and computed apart, and the results are written back by row;
//! - only prefill: the chunk delta rule.

use crate::config::Qwen4ExpModelCfg;
use kernel::bridge::DType;
use kernel::Dim;
use language::batch::RowCountSource;
use language::dsl::{self, Extent, Stash, Tensor};
use op::{self, GdnHeads, GdnState, GdnVerifyLaunch, GemmOutput, RowCopyOutput, ShortConvWeight};

use super::batch::{
    beta_gate_overlaps, fused_verify, has_prefill_rows, only_unfused_verify, unfused_verify, verify_beside_prefill, PREFILL_REQUESTS, PREFILL_ROWS, UNFUSED_VERIFY_REQUESTS,
    VERIFY_REQUESTS, VERIFY_ROWS,
};
use super::{linear_weight, ACTIVATION, AUX_STREAM};

/// vLLM `MAX_FUSED_GDN_MTP_TOKENS`: the most rows per request the fused kernel takes.
const LONGEST_FUSED_VERIFY: u32 = 8;
/// The value heads / key heads ratios the fused kernel is instantiated for.
const FUSED_VERIFY_HEAD_RATIOS: [u32; 5] = [1, 2, 3, 4, 8];
/// State rows are int32.
const INDEX_BYTES: u32 = 4;

/// Whether a step with only verify requests can use the fused kernel.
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

/// One class's rows (verify or prefill), projected.
#[derive(Stash)]
struct ClassRows {
    qkv: Tensor,
    /// Parts beta and gate.
    beta_gate: Tensor,
}

impl GatedDeltaNet {
    pub fn new(layer: usize, model: &Qwen4ExpModelCfg, verify_width: u32) -> Self {
        assert_eq!(model.gdn_value_heads % model.gdn_key_heads, 0, "GDN value heads should be a multiple of its key heads");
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
        let project_beta_gate = || op::gemm("gdn.ba_proj", input, self.beta_gate_proj.transposed(), GemmOutput::New);
        let (beta_gate_done, concurrent_beta_gate) = dsl::start_async(AUX_STREAM, || dsl::when(&beta_gate_overlaps(), project_beta_gate));
        let qkvz = op::gemm("gdn.qkvz_proj", input, self.qkvz_proj.transposed(), GemmOutput::New);
        dsl::define_parts(qkvz, &[("qkv", self.heads.conv_channels()), ("output_gate", value_width)]);
        dsl::wait(beta_gate_done);
        let serial_beta_gate = dsl::when(&beta_gate_overlaps().negated(), project_beta_gate);
        let beta_gate = dsl::select(&beta_gate_overlaps(), concurrent_beta_gate, serial_beta_gate, "gdn.beta_gate");

        // The projections run in the graph on the padded rows; this middle part runs outside it on the real rows.
        let real_rows = |tensor: Tensor, name: &str| dsl::view_with_rows(tensor, RowCountSource::Tokens, &format!("gdn.real_{name}"));
        let (qkv, output_gate) = (real_rows(dsl::part(qkvz, "qkv"), "qkv"), real_rows(dsl::part(qkvz, "output_gate"), "output_gate"));
        let beta_gate = real_rows(beta_gate, "beta_gate");
        dsl::define_parts(beta_gate, &[("beta", self.heads.value_heads.clone()), ("gate", self.heads.value_heads.clone())]);
        let gated = dsl::if_else(&fused_verify(), "gdn.gated_output",
            || self.fused_verify(qkv, beta_gate, output_gate), || self.separate_core(qkv, beta_gate, output_gate));
        // The padded rows are never written; what the projection makes of them is not read.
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

    /// Verify and prefill each compute their core, then go through the gated norm together.
    fn separate_core(&self, qkv: Tensor, beta_gate: Tensor, output_gate: Tensor) -> Tensor {
        let verify_rows = self.rows_of_class("verify", VERIFY_ROWS, qkv, beta_gate);
        let prefill_rows = self.rows_of_class("prefill", PREFILL_ROWS, qkv, beta_gate);
        let verified = dsl::when(&unfused_verify(), || self.verify(verify_rows.qkv, verify_rows.beta_gate));
        let prefilled = dsl::when(&has_prefill_rows(), || self.prefill(prefill_rows.qkv, prefill_rows.beta_gate));

        let core_output = dsl::if_else(&verify_beside_prefill(), "gdn.core_output", || {
            let core_output = dsl::uninitialized_activation("gdn.scattered_output", vec![Extent::BatchRows(RowCountSource::Tokens), Extent::Fixed(self.heads.value_width())], ACTIVATION, false);
            for (name, output, rows) in [("verify", verified, VERIFY_ROWS), ("prefill", prefilled, PREFILL_ROWS)] {
                op::indexed_row_copy(&format!("gdn.{name}_output_index_copy"), output, rows, "index_copy", RowCopyOutput::Into(core_output));
            }
            core_output
        }, || {
            let all_rows = |output: Tensor, name: &str| dsl::view_with_rows(output, RowCountSource::Tokens, &format!("gdn.all_{name}_output"));
            // The delta rule of a step with only prefill writes where the norm reads.
            dsl::if_else(&only_unfused_verify(), "gdn.one_class_output",
                || op::elementwise("gdn.verify_output_copy", &[all_rows(verified, "verify")], vec![self.heads.value_width()], ACTIVATION), || all_rows(prefilled, "prefill"))
        });
        op::gdn_gated_rms_norm("gdn.gated_norm", core_output, output_gate, self.output_norm)
    }

    /// In a mixed batch, selects one class's rows by index; with only one class, that is every row.
    fn rows_of_class(&self, class: &str, rows: RowCountSource, qkv: Tensor, beta_gate: Tensor) -> ClassRows {
        let whole = |tensor: Tensor, name: &str| dsl::view_with_rows(tensor, rows, &format!("gdn.{class}_all_{name}"));
        let class_rows = dsl::if_else(&verify_beside_prefill(), &format!("gdn.{class}_rows"), || {
            let select = |name: &str, tensor: Tensor| op::indexed_row_copy(&format!("gdn.{class}_{name}_select"), tensor, rows, "index_select", RowCopyOutput::New);
            let qkv = select("qkv", qkv);
            let [beta, gate] = ["beta", "gate"].map(|part| select(part, dsl::part(beta_gate, part)));
            // beta and gate are always read as a pair from here on, so they count as one packed tensor.
            ClassRows { qkv, beta_gate: op::packed(&format!("gdn.{class}_beta_gate"), &[beta, gate], 1) }
        }, || ClassRows { qkv: whole(qkv, "qkv"), beta_gate: whole(beta_gate, "beta_gate") });
        let beta_gate = class_rows.beta_gate;
        dsl::define_parts(beta_gate, &[("beta", self.heads.value_heads.clone()), ("gate", self.heads.value_heads.clone())]);
        class_rows
    }

    /// Causal conv; query, key and value each copied to be contiguous and joined; recurrence. Beta and gate are copied too, unless they
    /// were selected.
    fn verify(&self, qkv: Tensor, beta_gate: Tensor) -> Tensor {
        let launch = self.verify_launch(UNFUSED_VERIFY_REQUESTS);
        let convolved = op::gdn_causal_conv_decode("gdn.verify.causal_conv", qkv, &self.conv, self.state.conv, self.conv_kernel_size.clone(), Some(&launch));
        dsl::define_parts(convolved, &[("query", self.heads.key_width()), ("key", self.heads.key_width()), ("value", self.heads.value_width())]);
        let parts = ["query", "key", "value"].map(|name| {
            let part = dsl::part(convolved, name);
            op::elementwise(&format!("gdn.verify.{name}_copy"), &[part], vec![part.last_dim()], ACTIVATION)
        });
        let packed = op::elementwise("gdn.verify.qkv_cat", &parts, vec![self.heads.conv_channels()], ACTIVATION);
        dsl::when(&only_unfused_verify(), || {
            for name in ["beta", "gate"] {
                op::elementwise(&format!("gdn.verify.{name}_copy"), &[dsl::part(beta_gate, name)], vec![self.heads.value_heads.clone()], ACTIVATION);
            }
        });
        op::gdn_recurrent_decode("gdn.verify.recurrent", packed, beta_gate, self.state.recurrent, &self.heads, Some(&launch))
    }

    /// Causal conv with its output prepared, then the chunk delta rule. Between them two launches pick the state row each request reads: its
    /// own, or none when it is new. (Above 8,191 tokens in at most three requests vLLM instead zeroes a new request's state, which takes two
    /// more such launches.)
    fn prefill(&self, qkv: Tensor, beta_gate: Tensor) -> Tensor {
        let (prepared, beta_decay) = op::gdn_prefill_conv_prep("gdn.prefill.conv_prep", qkv, &self.conv, beta_gate, self.state.conv, &self.heads, self.conv_kernel_size.clone());
        let index_rows = |name: &str, read_bytes: u32| op::elementwise_with_bytes(name, &[], PREFILL_REQUESTS, read_bytes.into(), INDEX_BYTES.into(), 1.into(), DType::Fp32);
        index_rows("gdn.prefill.no_state_row", 0);
        index_rows("gdn.prefill.state_row_select", INDEX_BYTES);
        op::gdn_chunk_delta_rule("gdn.prefill.chunk_delta_rule", prepared, beta_decay, self.state.recurrent, &self.heads)
    }
}
