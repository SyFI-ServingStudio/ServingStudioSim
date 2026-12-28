//! KDA（Kimi Delta Attention）子层：`worklet/glm53_kda_attn_local.rs` 的 DSL 版本，一个 TP rank 的视角。

use crate::unison::model::glm53_flash_config::Glm53FlashModelCfg;
use crate::timing::bridge::DType;
use crate::timing::Dim;
use crate::contract::kv_layout::{KvElements, KvPrecision};
use crate::unison::batch::{BatchPredicate, IterationBatch, RowCountSource};
use crate::unison::config_constants::ConfigConstants;
use crate::unison::dsl::{self, Approximation, Extent, Tensor};
use crate::unison::op::math::FUSED_RMS_NORM_GATED_EPS;
use crate::unison::op::{self, GdnVerifyLaunch, GemmOutput, KdaDecay, ShortConvWeight, StateCopy};

/// vLLM 按 4096 字节一段 gather / scatter 递推状态。
const STATE_TRANSFER_UNIT_BYTES: u32 = 4096;

/// 投机验证部署里 KDA 怎么跑；普通解码不给（[`KdaAttentionBlock::new`]）。
#[derive(Clone, Copy, Debug)]
pub struct KdaVerify {
    /// 每个 decode 请求的行数：1 + draft 数。
    pub width: u32,
    pub method: KdaVerifyMethod,
    /// 请求状态池里递推状态的 dtype。
    pub state_dtype: DType,
    /// f_b 和 g_b 两个门的上投影合成一次 batched gemm。
    pub merged_gate_up: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KdaVerifyMethod {
    /// 每个位置各存一份完整状态，不需要提交。
    RecurrentPerPosition,
    /// 每行只存修正量，接受后另有一次提交（[`KdaAttentionBlock::commit`]）。fused_conv：短卷积和验证一次发射。
    RecoverSsm { fused_conv: bool },
}

/// 投机验证时 attention 批次里只含 prefill 请求的那部分（[`kda_verify_batch`]）。
pub(super) const PREFILL_BATCH: &str = "prefill_requests";

/// 投机验证的 attention 批次再加上只含 prefill 请求的 named batch：prefill 请求走 chunk kernel、decode 请求走验证 kernel，
/// 两边各按自己的请求计价。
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

/// 一个 rank 的 attention 批次里 [`PREFILL_BATCH`] 的行：排在 decode 行之后。在 attention 批次上调用。
pub(super) fn prefill_rows(value: Tensor, name: &str) -> Tensor {
    let after_decode = dsl::view_rows_after(value, RowCountSource::DecodeRows, RowCountSource::PrefillTokens, &format!("{name}.after_decode"));
    dsl::on_batch(PREFILL_BATCH, || dsl::view_leading_rows(after_decode, RowCountSource::Tokens, name))
}

/// 一个 rank 替自己的请求保留的状态。
#[derive(Clone, Copy)]
struct KdaRequestStates {
    /// 递推状态 [Requests, heads, head_dim, head_dim]。
    ssm: Tensor,
    /// 卷积窗口 [Requests, 3·value_width, kernel_size - 1]；验证时窗口多留 width - 1 行，好退回到接受的位置。
    conv: Tensor,
    /// RecoverSSM 验证每行存的修正量（fp32）和 key / gate，提交时读。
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
    /// 输出 norm 的权重 [head_dim]，各头共用。
    output_norm: Tensor,
    /// q‖k‖v 的短卷积。checkpoint 里是分开的三份 bf16（q_conv1d、k_conv1d、v_conv1d），引擎转成 fp32 拼在一起。
    conv: ShortConvWeight,
    decay: KdaDecay,
    /// 这个 rank 保留的状态。头切给一组 rank 时仍是全部头（[`KdaAttentionBlock::sharing_requests`]）。
    states: KdaRequestStates,
    /// 合并的 f_b ‖ g_b [2, value_width, gate_rank]，代替 f_b_proj 和 g_b_proj。
    gate_up_proj: Option<Tensor>,
    conv_kernel_size: Dim,
    verify: Option<KdaVerify>,
    /// 引擎把有间隔的 q/k/v 直接交给 FlashKDA（没有部署选项 `kda_qkv_copies`）。
    strided_qkv: bool,
    num_heads: Dim,
    value_width: Dim,
    gate_rank: Dim,
}

impl KdaAttentionBlock {
    pub fn new(layer: usize, model: &Glm53FlashModelCfg, tensor_parallel_size: &Dim, strided_qkv: bool, constants: &ConfigConstants) -> Self {
        Self::with_verify(layer, model, tensor_parallel_size, None, strided_qkv, constants)
    }

    /// 几个 DP rank 合成一组，把组里全部请求的头切开算（每个 rank heads / group_size 个头）；请求的状态仍整份归它所在的 rank，
    /// 所以 cache 布局和提交都按全部头算。
    pub fn sharing_requests(layer: usize, model: &Glm53FlashModelCfg, group_size: &Dim, verify: Option<KdaVerify>, strided_qkv: bool, constants: &ConfigConstants) -> Self {
        let prefix = format!("layers.{layer}.kda");
        let states = KdaRequestStates::new(&prefix, model, &Dim::param("kda_heads", model.kda_num_heads), verify);
        Self::assemble(&prefix, model, group_size, verify, states, strided_qkv, constants)
    }

    /// 同一层、同一份请求状态，不切头的那套权重：整层 context parallel 的一段在一个 rank 上算全部头。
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
        // 头按 TP 切分；head_dim 和 gate 的低秩宽度（= head_dim）不切。
        let num_heads = Dim::param("kda_heads", model.kda_num_heads) / tensor_parallel_size.clone();
        let head_dim = Dim::param("kda_head_dim", model.kda_head_dim);
        let gate_rank = Dim::param("kda_gate_rank", model.kda_head_dim);
        let value_width = num_heads.clone() * head_dim.clone();
        let conv_channels = 3 * value_width.clone();
        let conv_kernel_size = Dim::param("short_conv_kernel_size", model.short_conv_kernel_size);
        let dtype = DType::Bf16;
        // in_proj 一次算出 q‖k‖v、每头的 beta 和两个门的低秩输入。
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

    /// 每请求跨迭代保留的状态字节（递推状态 + 卷积窗口），给 KV cache 布局用。
    pub fn state_bytes_per_request(&self) -> u64 {
        dsl::bytes_per_request(self.states.ssm) + dsl::bytes_per_request(self.states.conv)
            + self.states.verify_cache.iter().flatten().map(|&cache| dsl::bytes_per_request(cache)).sum::<u64>()
    }

    /// 一个请求占几份 [`Self::state_bytes_per_request`]：逐位置验证每个位置一份。
    pub fn states_per_request(&self) -> u32 {
        self.verify.filter(|verify| verify.method == KdaVerifyMethod::RecurrentPerPosition).map_or(1, |verify| verify.width)
    }

    /// 每请求的递推状态，全部头。
    pub fn ssm_state(&self) -> Tensor {
        self.states.ssm
    }

    /// 状态各部分的存储精度，给 KV cache 布局用。
    pub fn state_precision(&self) -> KvPrecision {
        let elements = |state: Tensor| KvElements::of(dsl::tensor_info(state).dtype);
        let mut tensors = vec![("ssm state", elements(self.states.ssm)), ("conv window", elements(self.states.conv))];
        if let Some([correction, key_gate]) = self.states.verify_cache {
            tensors.extend([("verify correction", elements(correction)), ("verify key/gate", elements(key_gate))]);
        }
        KvPrecision::mixed(&tensors)
    }

    /// 头切给一组 rank、请求的状态整份归其中一个。
    fn shares_requests(&self) -> bool {
        dsl::tensor_info(self.states.ssm).shape[1].fixed().get() != self.num_heads.get()
    }

    /// 这个 rank 算的那些头的 (递推状态, 卷积窗口)。状态整份归请求所在的 rank、头切给一组 rank 时，是其中一段：段怎么到各 rank
    /// 手里原 arch 不计价。
    /// 状态是当前批次里那些请求的。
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

    /// 整层 context parallel 的一段（批次里只有这个 rank 的各段，都是 prefill）：在这个 rank 上算全部头。chunk prefill 跑三遍：
    /// 从零状态算输出、算这一段的状态映射、拿到前面各段的状态之后修正。
    pub fn forward_segments(&self, hidden: Tensor) -> Tensor {
        self.verify.expect("整层 context parallel 只有投机验证的部署有");
        self.forward_with(hidden, &["kda.chunk_prefill_map", "kda.chunk_prefill_correction"])
    }

    /// hidden: [Tokens, hidden]（真实行）。返回 o_proj 的部分和 [Tokens, hidden]。
    pub fn forward(&self, hidden: Tensor) -> Tensor {
        self.forward_with(hidden, &[])
    }

    /// extra_chunk_passes：chunk prefill 之后按同样的形状再跑的几遍。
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

        // 有 prefill 的迭代走 chunk kernel（顺带处理 decode 序列），前后 gather / scatter 递推状态；
        // 纯 decode 迭代走递推 kernel。chunk kernel 不吃 beta logits 时前面多一个 sigmoid（编译时按 chunk kernel 的
        // backend 决定是否计价，slot 恒在）。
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

    /// 投机验证：prefill 请求走 chunk kernel（[`PREFILL_BATCH`]），decode 请求每个 width 行走验证 kernel；两者是各自的发射，混合批次都跑。
    fn verify_forward(&self, projected: Tensor, verify: KdaVerify, extra_chunk_passes: &[&str]) -> Tensor {
        let (forget_gate, output_gate) = match self.gate_up_proj {
            Some(weight) => {
                // f_a 和 g_a 在 in_proj 的输出里相邻，两个低秩输入一次 batched gemm 展开。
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
            // 收齐的行先按 rank 排，每个 rank 里各有 decode 行和 prefill 行：prefill 行不相连。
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
        // 后面按整批的行读它，其中只有 prefill 行有值。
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
        // 混合批次里 prefill 行和 decode 行各取各的输出；汇合不发射 kernel。
        let attended = dsl::select(&has_prefill, prefill_output, decode_output, "kda.core_output");
        let gated = op::sigmoid_gated_rms_norm("kda.gated_norm", attended, output_gate, self.output_norm, Some(FUSED_RMS_NORM_GATED_EPS));
        op::gemm("kda.o_proj", gated, self.o_proj.transposed(), GemmOutput::New)
    }

    /// RecoverSSM 验证之后把接受的行折进状态：layers 是同一个 KV cache 组的各层，一次发射。
    pub fn commit(name: &str, layers: &[&KdaAttentionBlock]) {
        let verify = layers[0].verify.expect("只有投机验证要提交");
        let states: Vec<Tensor> = layers.iter().map(|layer| layer.states.ssm).collect();
        op::kda_recoverssm_commit(name, &states, layers[0].states.conv.dtype(), verify.width);
    }
}
