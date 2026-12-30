//! Qwen3.8-27B-NVFP4 on vLLM, one GPU: Gated DeltaNet (GDN) layers alternate with output-gated GQA layers; every FFN is a dense MLP.
//! Follows the vLLM fork of its captures, 892da082 on SM100 and e1423a4d on SM90. The GPU decides which kernels run the fp8 and NVFP4
//! linears and the attention ([`KernelPath`]).
//!
//! Each norm kernel also adds up the pending terms (residual, attention output, MLP output), so layers pass on the terms not yet added.
//! The GDN recurrence takes one of three paths: a pure decode batch is one packed launch; prefill runs the chunk delta rule; in a mixed
//! batch the decode rows are copied out, run through their own recurrence and put back by request.

pub mod archs;
pub mod config;

use crate::config::{Qwen35LinearPrecision, Qwen35Mixer, Qwen35ModelCfg, Qwen35Precisions};
use crate::config::{Qwen35VllmParallel, kv_cache_layout};
use common::gpu::compute_capability;
use kernel::bridge::DType;
use kernel::kernels::{
    ElementwiseSpec, Fa3VarlenAttentionSpec, GdnCausalConvDecodeSpec, GdnCausalConvPrefillSpec, GdnChunkDeltaRuleSpec, GdnGatedRmsNormSpec, GdnPrefillPostConvSpec, GdnRecurrentDecodeSpec,
    IndexedRowCopySpec, KvCacheAppendSpec, MultiAddRmsNormSpec, Nvfp4QuantSpec, PagedAttnBatchDecodeSpec, PagedAttnBatchPrefillSpec, QkRmsNormRopeGateSpec,
    SiluAndMulSpec, SingleGemmSpec, StaticFp8QuantSpec,
};
use kernel::{BackendDefaults, BuildError, Dim, PerfApiBridge};
use language::batch::{BatchPredicate, IterationBatch, RowCountSource};
use language::compile::{CompiledProgram, LayerFolding};
use language::dsl::{self, program, Extent, Tensor};
use model_shared::iterwise::{single_group, sorted_capture_sizes, UnisonIterwiseModel};
use op::{self, AttentionHeads, GdnHeads, GdnState, GemmOutput, MultiAddNormStores, PagedKvCache, RowCopyOutput, ShortConvWeight, VarlenAttentionHeads};

const ACTIVATION: DType = DType::Bf16;
const KV_DTYPE: DType = DType::Fp8E4m3;
const KV_BLOCK_SIZE: u32 = 16;
/// Row numbers and token indices are int64.
const INDEX_BYTES: u32 = 8;

/// The arch, in build errors.
const MODEL_KIND: &str = "qwen35_vllm_nvfp4_gdn_dense";

/// The linear layer precisions this model is written for; other combinations have no kernels.
const PRECISIONS: Qwen35Precisions = Qwen35Precisions {
    gdn_in_proj_qkvz: Qwen35LinearPrecision::Fp8Tensor,
    gdn_in_proj_ba: Qwen35LinearPrecision::Bf16,
    gdn_out_proj: Qwen35LinearPrecision::Fp8Tensor,
    gqa_qkv_proj: Qwen35LinearPrecision::Fp8Tensor,
    gqa_o_proj: Qwen35LinearPrecision::Fp8Tensor,
    mlp: Qwen35LinearPrecision::Nvfp4,
    lm_head: Qwen35LinearPrecision::Nvfp4,
};

// Row counts the deployment computes per batch (see deployment_batch).
/// Rows of the GDN core output: the padded rows when a pure decode replays the full graph, else the real rows.
const CORE_ROWS: RowCountSource = RowCountSource::Named("core_rows");
/// Requests in the packed launch of a pure decode; 0 when there is prefill.
const PACKED_DECODES: RowCountSource = RowCountSource::Named("packed_decodes");
/// Decode requests in a mixed batch; 0 when the batch is not mixed.
const MIXED_DECODES: RowCountSource = RowCountSource::Named("mixed_decodes");
/// Rows a mixed batch puts back by request; 0 when the batch is not mixed.
const MIXED_ROWS: RowCountSource = RowCountSource::Named("mixed_rows");
const PREFILL_REQUESTS: RowCountSource = RowCountSource::Named("prefill_requests");
const PREFILL_TOKENS: RowCountSource = RowCountSource::Named("prefill_tokens");
/// Batch size of the decode attention launch: padded when a pure decode replays the full graph.
const DECODE_ATTENTION_ROWS: RowCountSource = RowCountSource::Named("decode_attention_rows");
/// Row counts the batches built here give (some only the named batch they are counted on).
const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    CORE_ROWS, PACKED_DECODES, MIXED_DECODES, MIXED_ROWS, PREFILL_REQUESTS, PREFILL_TOKENS, DECODE_ATTENTION_ROWS,
];
const IS_MIXED: &str = "mixed";

/// The kernels vLLM picks by the GPU's compute capability.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KernelPath {
    /// FlashInfer runs the fp8 and NVFP4 linears and the attention, prefill and decode requests in a launch each.
    Sm100,
    /// CUTLASS runs the fp8 linears, Marlin the NVFP4 ones on the bf16 activation, and FlashAttention 3 the attention, one launch for
    /// the whole batch.
    Sm90,
}

impl KernelPath {
    fn of(gpu_name: &str) -> Result<Self, BuildError> {
        match compute_capability(gpu_name) {
            Some((10, _)) => Ok(KernelPath::Sm100),
            Some((9, 0)) => Ok(KernelPath::Sm90),
            capability => Err(BuildError::FitFailed {
                kind: MODEL_KIND,
                reason: format!("{gpu_name} has compute capability {capability:?}; this model is written for 9.0 and 10.x"),
            }),
        }
    }

    /// Backends of the kernels that differ between the paths.
    fn backend_defaults(self, defaults: BackendDefaults) -> BackendDefaults {
        match self {
            KernelPath::Sm100 => defaults
                .kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["flashinfer_fp8_tensor"])
                .kind_with_dtype::<SingleGemmSpec>(DType::Nvfp4E2m1, &["flashinfer_cutedsl"])
                .kind::<Nvfp4QuantSpec>(&["vllm_cuda"])
                .kind::<PagedAttnBatchPrefillSpec>(&["flashinfer_trtllm_gen"])
                .kind::<PagedAttnBatchDecodeSpec>(&["flashinfer_trtllm_gen"])
                .kind::<KvCacheAppendSpec>(&["vllm_cuda"]),
            KernelPath::Sm90 => defaults
                .kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["vllm_cutlass_fp8_tensor"])
                .kind_with_dtype::<SingleGemmSpec>(DType::Nvfp4E2m1, &["vllm_marlin_nvfp4"])
                .kind::<Fa3VarlenAttentionSpec>(&["vllm_fa3"])
                .kind::<KvCacheAppendSpec>(&["vllm_cuda_packed_kv"]),
        }
    }
}

/// Default candidate backends of every kernel.
fn backend_defaults(model: &Qwen35ModelCfg, path: KernelPath) -> BackendDefaults {
    let mut defaults = path.backend_defaults(BackendDefaults::new())
        .kind::<MultiAddRmsNormSpec>(&["vllm_inductor"])
        .kind::<StaticFp8QuantSpec>(&["vllm_inductor"])
        .kind::<SiluAndMulSpec>(&["vllm_inductor"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear_vllm"])
        .kind::<ElementwiseSpec>(&["torch"])
        .kind::<IndexedRowCopySpec>(&["torch"])
        .kind::<GdnCausalConvPrefillSpec>(&["vllm_triton"])
        .kind::<GdnPrefillPostConvSpec>(&["vllm_triton"])
        .kind::<GdnChunkDeltaRuleSpec>(&["flashinfer"])
        .kind::<GdnCausalConvDecodeSpec>(&["vllm_triton"])
        .kind::<GdnRecurrentDecodeSpec>(&["vllm_triton"])
        .kind::<GdnGatedRmsNormSpec>(&["vllm_triton"])
        .kind::<QkRmsNormRopeGateSpec>(&["vllm_triton"]);
    if model.mixers.contains(&Qwen35Mixer::Gdn) {
        for (call, backend) in [
            ("gdn.core_output_zero", "triton"),
            ("gdn.decode_qk_copy.query", "torch_strided_copy"),
            ("gdn.decode_qk_copy.key", "torch_strided_copy"),
            ("gdn.decode_v_copy", "torch_strided_copy"),
            ("gdn.core_output_copy", "torch_strided_copy"),
            ("gdn.decode_qkv_cat", "torch_cat"),
            ("gdn.output_cat", "torch_cat"),
            ("gdn.mixed_decode_recurrent", "vllm_triton_sigmoid_gating"),
        ] {
            defaults = defaults.call(call, &[backend]);
        }
    }
    defaults
}

struct Qwen35 {
    hidden: Dim,
    layers: Vec<Layer>,
    final_norm: Tensor,
    lm_head: Tensor,
    path: KernelPath,
}

struct Layer {
    input_norm: Tensor,
    mixer: Mixer,
    post_attention_norm: Tensor,
    mlp: DenseMlp,
}

enum Mixer {
    Gdn(GatedDeltaNet),
    Gqa(GatedAttention),
}

/// Gated DeltaNet: the qkvz and beta/gate projections, a causal conv and the recurrence, then a norm gated by z.
struct GatedDeltaNet {
    qkvz_proj: Tensor,
    beta_gate_proj: Tensor,
    out_proj: Tensor,
    output_norm: Tensor,
    conv: ShortConvWeight,
    heads: GdnHeads,
    state: GdnState,
    conv_kernel_size: u32,
}

impl GatedDeltaNet {
    fn new(layer: usize, model: &Qwen35ModelCfg, hidden: &Dim) -> Self {
        let heads = GdnHeads { key_heads: model.gdn_key_heads.into(), value_heads: model.gdn_value_heads.into(), key_head_dim: model.gdn_key_head_dim.into(), value_head_dim: model.gdn_value_head_dim.into() };
        let weight = |name: &str, rows: Dim, columns: Dim, dtype| dsl::parameter(&format!("layers.{layer}.gdn.{name}.weight"), vec![rows, columns], dtype);
        let state = |name: &str, row: Vec<Dim>, dtype| {
            let shape = [Extent::BatchRows(RowCountSource::Requests)].into_iter().chain(row.into_iter().map(Extent::Fixed)).collect();
            dsl::request_state(&format!("layers.{layer}.gdn.{name}"), shape, dtype)
        };
        GatedDeltaNet {
            qkvz_proj: weight("qkvz_proj", heads.conv_channels() + heads.value_width(), hidden.clone(), DType::Fp8E4m3),
            beta_gate_proj: weight("ba_proj", 2 * heads.value_heads.clone(), hidden.clone(), ACTIVATION),
            out_proj: weight("out_proj", hidden.clone(), heads.value_width(), DType::Fp8E4m3),
            output_norm: dsl::parameter(&format!("layers.{layer}.gdn.output_norm.weight"), vec![heads.value_head_dim.clone()], ACTIVATION),
            state: GdnState {
                conv: state("conv_state", vec![heads.conv_channels(), (model.gdn_conv_kernel - 1).into()], ACTIVATION),
                recurrent: state("recurrent_state", vec![heads.value_heads.clone(), heads.key_head_dim.clone(), heads.value_head_dim.clone()], model.gdn_state_dtype),
            },
            conv: ShortConvWeight::declare(&format!("layers.{layer}.gdn"), heads.conv_channels(), model.gdn_conv_kernel.into(), ACTIVATION, None, true),
            heads,
            conv_kernel_size: model.gdn_conv_kernel,
        }
    }

    fn forward(&self, normed: Tensor, quantized: Tensor) -> Tensor {
        let value_width = self.heads.value_width();
        let value_bytes = value_width.clone() * ACTIVATION.size_bytes();
        let qkvz = op::gemm("gdn.qkvz_proj", quantized, self.qkvz_proj.transposed(), GemmOutput::New);
        dsl::define_parts(qkvz, &[("qkv", self.heads.conv_channels()), ("z", value_width.clone())]);
        let (qkv, z) = (dsl::part(qkvz, "qkv"), dsl::part(qkvz, "z"));
        let beta_gate = op::gemm("gdn.ba_proj", normed, self.beta_gate_proj.transposed(), GemmOutput::New);
        dsl::define_parts(beta_gate, &[("beta", self.heads.value_heads.clone()), ("gate", self.heads.value_heads.clone())]);
        let core_output = op::elementwise_with_bytes("gdn.core_output_zero", &[], RowCountSource::PaddedTokens, 0.into(), value_bytes.clone(), value_width.clone(), ACTIVATION);
        for name in ["beta", "gate"] {
            op::elementwise(&format!("gdn.ba_contiguous.{name}"), &[dsl::part(beta_gate, name)], vec![self.heads.value_heads.clone()], ACTIVATION);
        }

        // A non-empty batch always takes one of the two branches; in a mixed batch the prefill branch also handles the decode requests.
        let decode_only = BatchPredicate::has_prefill().negated();
        let recurrent = dsl::if_else(&decode_only, "gdn.recurrent_output", || self.packed_decode(qkv, beta_gate), || self.prefill_and_decode(qkv, beta_gate));
        op::copy_layout("gdn.core_output_copy", recurrent);
        // The copy above fills the zeroed core_output; padded rows stay 0.
        let gated = op::gdn_gated_rms_norm("gdn.gated_norm", core_output, z, self.output_norm);
        let output = op::static_fp8_quant("gdn.out_quant", &[gated], None);
        op::gemm("gdn.out_proj", output, self.out_proj.transposed(), GemmOutput::New)
    }

    /// No prefill: all requests are packed into one conv and one recurrence.
    fn packed_decode(&self, qkv: Tensor, beta_gate: Tensor) -> Tensor {
        let [qkv, beta_gate] = [(qkv, "decode_qkv"), (beta_gate, "decode_beta_gate")].map(|(tensor, name)| dsl::view_with_rows(tensor, PACKED_DECODES, &format!("gdn.{name}")));
        let convolved = op::gdn_causal_conv_decode("gdn.decode.causal_conv", qkv, &self.conv, self.state.conv, self.conv_kernel_size.into(), None);
        let output = op::gdn_recurrent_decode("gdn.decode.recurrent", convolved, beta_gate, self.state.recurrent, &self.heads, None);
        dsl::view_with_rows(output, CORE_ROWS, "gdn.packed_output")
    }

    fn prefill_and_decode(&self, qkv: Tensor, beta_gate: Tensor) -> Tensor {
        let prefilled = op::gdn_prefill("gdn.prefill", qkv, &self.conv, beta_gate, self.state, &self.heads, self.conv_kernel_size.into(), true);
        let mixed = BatchPredicate::flag(IS_MIXED);
        let decoded = dsl::when(&mixed, || self.mixed_decode(qkv, beta_gate));
        // Three int64 index tensors (request boundaries, state rows and so on) go to the GPU; two Fp32 columns stand for one int64.
        for index in 0..3 {
            let ids = dsl::input_port(&format!("gdn.prefill_index.{index}"), vec![Extent::BatchRows(PREFILL_REQUESTS), Extent::Fixed(Dim::lit(2))], DType::Fp32, false);
            op::elementwise_with_bytes(&format!("gdn.prefill_index_copy.{index}"), &[ids], PREFILL_REQUESTS, INDEX_BYTES.into(), INDEX_BYTES.into(), 2.into(), DType::Fp32);
        }
        // Recurrent state: gather, zero the new requests' state, scatter back.
        for (name, operation) in [("state_gather", "gather"), ("state_zero", "masked_zero"), ("state_scatter", "scatter")] {
            op::indexed_row_copy(&format!("gdn.{name}"), self.state.recurrent, PREFILL_REQUESTS, operation, RowCopyOutput::Into(self.state.recurrent));
        }
        let gate_bytes = self.heads.value_heads.clone() * DType::Fp32.size_bytes();
        op::elementwise_with_bytes("gdn.g_exp", &[dsl::part(beta_gate, "gate")], PREFILL_TOKENS, gate_bytes.clone(), gate_bytes, self.heads.value_heads.clone(), DType::Fp32);
        dsl::if_else(&mixed, "gdn.output_with_prefill", || {
            let value_bytes = self.heads.value_width() * ACTIVATION.size_bytes();
            let concatenated = op::elementwise_with_bytes("gdn.output_cat", &[prefilled, decoded], MIXED_ROWS, value_bytes.clone(), value_bytes, self.heads.value_width(), ACTIVATION);
            dsl::view_with_rows(concatenated, CORE_ROWS, "gdn.mixed_output")
        }, || dsl::view_with_rows(prefilled, CORE_ROWS, "gdn.prefill_output"))
    }

    /// Decode rows of a mixed batch: query, key and value are each copied to be contiguous, joined, and run through one recurrence.
    fn mixed_decode(&self, qkv: Tensor, beta_gate: Tensor) -> Tensor {
        dsl::define_parts(qkv, &[("query", self.heads.key_width()), ("key", self.heads.key_width()), ("value", self.heads.value_width())]);
        let copy = |call: &str, part: &str| {
            let rows = dsl::view_with_rows(dsl::part(qkv, part), MIXED_DECODES, &format!("gdn.decode_{part}"));
            op::elementwise(call, &[rows], vec![rows.last_dim()], ACTIVATION)
        };
        let parts = [copy("gdn.decode_qk_copy.query", "query"), copy("gdn.decode_qk_copy.key", "key"), copy("gdn.decode_v_copy", "value")];
        let packed = op::elementwise("gdn.decode_qkv_cat", &parts, vec![self.heads.conv_channels()], ACTIVATION);
        let beta_gate = dsl::view_with_rows(beta_gate, MIXED_DECODES, "gdn.mixed_beta_gate");
        op::gdn_recurrent_decode("gdn.mixed_decode_recurrent", packed, beta_gate, self.state.recurrent, &self.heads, None)
    }
}

/// Output-gated GQA: the QKV projection also yields a gate as wide as the query; the KV cache is fp8.
struct GatedAttention {
    qkv_proj: Tensor,
    o_proj: Tensor,
    heads: AttentionHeads,
    rotary_dim: u32,
    mrope: bool,
    path: KernelPath,
    /// Tokens of a KV page: the hybrid allocator grows it until one page holds a GDN layer's state.
    page_tokens: u32,
    /// Tokens of a page of the cache view the KV append writes. FlashAttention takes any multiple of 16, so on SM90 the append and
    /// the attention both see the whole page. On SM100 FlashInfer takes 16, 32, 64 or a larger power of two and vLLM views the
    /// 1568-token page as 32-token ones; the rows are keyed on 16. vLLM also packs K and V in the last dimension on both: the SM90
    /// rows do, the SM100 rows (`vllm_cuda`, NHD where the engine has HND) do not.
    append_page_tokens: u32,
    /// Tokens of the longest step the deployment replays as a CUDA graph.
    graph_tokens: u32,
}

impl GatedAttention {
    fn new(layer: usize, model: &Qwen35ModelCfg, hidden: &Dim, path: KernelPath, graph_tokens: u32) -> Self {
        let heads = AttentionHeads { query_heads: model.gqa_heads.into(), kv_heads: model.gqa_kv_heads.into(), head_dim: model.gqa_head_dim.into() };
        let weight = |name: &str, rows: Dim, columns: Dim| dsl::parameter(&format!("layers.{layer}.gqa.{name}.weight"), vec![rows, columns], DType::Fp8E4m3);
        let query_width = heads.query_heads.clone() * heads.head_dim.clone();
        let page_tokens = kv_cache_layout(model).engine.block_tokens.unwrap_or(KV_BLOCK_SIZE);
        GatedAttention {
            qkv_proj: weight("qkv_proj", 2 * query_width.clone() + 2 * heads.kv_heads.clone() * heads.head_dim.clone(), hidden.clone()),
            o_proj: weight("o_proj", hidden.clone(), query_width),
            heads,
            rotary_dim: model.rotary_dim,
            mrope: model.mrope,
            path,
            page_tokens,
            append_page_tokens: match path {
                KernelPath::Sm100 => KV_BLOCK_SIZE,
                KernelPath::Sm90 => page_tokens,
            },
            graph_tokens,
        }
    }

    fn forward(&self, quantized: Tensor) -> Tensor {
        let AttentionHeads { query_heads, kv_heads, head_dim } = self.heads.clone();
        let (query_width, kv_width) = (query_heads.clone() * head_dim.clone(), kv_heads.clone() * head_dim.clone());
        let packed = op::gemm("gqa.qkv_proj", quantized, self.qkv_proj.transposed(), GemmOutput::New);
        let rotated = op::qk_rms_norm_rope_gate("gqa.qk_norm_rope_gate", packed, &self.heads, self.rotary_dim.into(), self.mrope);
        dsl::define_parts(rotated, &[("gate", query_width.clone()), ("query", query_width), ("key", kv_width.clone()), ("value", kv_width)]);
        let query = op::static_fp8_quant("gqa.query_quant", &[dsl::part(rotated, "query")], None);
        // The KV append and attention run outside the full graph on the real rows; only a pure decode's attention is padded with it.
        let [key, value] = ["key", "value"].map(|part| dsl::view_with_rows(dsl::part(rotated, part), RowCountSource::Tokens, &format!("gqa.new_{part}")));
        let append_heads = VarlenAttentionHeads { query_heads, kv_heads, head_dim: head_dim.clone(), value_head_dim: head_dim };
        op::kv_cache_append("gqa.kv_append", key, value, &append_heads,
            &PagedKvCache { dtype: KV_DTYPE, block_size: self.append_page_tokens, layout: "NHD".to_string(), scale_granularity: "tensor".to_string() });
        let attention = dsl::variant("gqa.attention", self.path, [
            (KernelPath::Sm100, &|| self.split_attention(query)),
            (KernelPath::Sm90, &|| op::fa3_varlen_attention("gqa.attention", query, &self.heads, KV_DTYPE, self.page_tokens, self.graph_tokens)),
        ]);
        let gated = op::gated_static_fp8_quant("gqa.gate_quant", attention, dsl::part(rotated, "gate"));
        op::gemm("gqa.o_proj", gated, self.o_proj.transposed(), GemmOutput::New)
    }

    /// The two launches each write the rows of their own requests into one output.
    fn split_attention(&self, query: Tensor) -> Tensor {
        let attention = dsl::uninitialized_activation("gqa.attention_output", query.shape(), ACTIVATION, false);
        op::paged_batch_prefill("gqa.prefill_attention", query, KV_DTYPE, attention, None, &self.heads);
        op::paged_batch_decode("gqa.decode_attention", query, KV_DTYPE, attention, 1, None, Some(DECODE_ATTENTION_ROWS), &self.heads);
        attention
    }
}

/// NVFP4 SwiGLU MLP. The activation function is a dedicated compiled kernel, not a row kernel estimated from bytes.
struct DenseMlp {
    gate_up: Tensor,
    down: Tensor,
    intermediate: Dim,
    path: KernelPath,
}

impl DenseMlp {
    fn forward(&self, normed: Tensor) -> Tensor {
        let gate_up = nvfp4_linear("mlp.gate_up", normed, self.gate_up, self.path);
        nvfp4_linear("mlp.down", op::silu_and_mul("mlp.silu_and_mul", gate_up, self.intermediate.clone()), self.down, self.path)
    }
}

/// SM90 has no NVFP4 arithmetic: Marlin takes the bf16 activation and unpacks the weight.
fn nvfp4_linear(name: &str, input: Tensor, weight: Tensor, path: KernelPath) -> Tensor {
    dsl::variant("nvfp4_linear", path, [
        (KernelPath::Sm100, &|| {
            let quantized = op::nvfp4_quant(&format!("{name}_input_quant"), input, 16, "swizzled_e4m3");
            op::gemm(name, quantized, weight.transposed(), GemmOutput::New)
        }),
        (KernelPath::Sm90, &|| op::gemm_with_quantized_weight(name, input, weight)),
    ])
}

impl Qwen35 {
    fn new(model: &Qwen35ModelCfg, path: KernelPath, graph_tokens: u32) -> Self {
        let hidden = Dim::param("hidden", model.hidden);
        let intermediate = Dim::param("intermediate", model.intermediate);
        let norm = |name: String| dsl::parameter(&name, vec![hidden.clone()], ACTIVATION);
        let mlp_weight = |layer: usize, name: &str, rows: Dim, columns: Dim| dsl::parameter(&format!("layers.{layer}.mlp.{name}.weight"), vec![rows, columns], DType::Nvfp4E2m1);
        Qwen35 {
            layers: model.mixers.iter().enumerate().map(|(layer, mixer)| Layer {
                input_norm: norm(format!("layers.{layer}.input_norm.weight")),
                mixer: match mixer {
                    Qwen35Mixer::Gdn => Mixer::Gdn(GatedDeltaNet::new(layer, model, &hidden)),
                    Qwen35Mixer::Gqa => Mixer::Gqa(GatedAttention::new(layer, model, &hidden, path, graph_tokens)),
                },
                post_attention_norm: norm(format!("layers.{layer}.post_attention_norm.weight")),
                mlp: DenseMlp {
                    gate_up: mlp_weight(layer, "gate_up", 2 * intermediate.clone(), hidden.clone()),
                    down: mlp_weight(layer, "down", hidden.clone(), intermediate.clone()),
                    intermediate: intermediate.clone(),
                    path,
                },
            }).collect(),
            final_norm: norm("final_norm.weight".to_string()),
            lm_head: dsl::parameter("lm_head.weight", vec![model.vocab_size.into(), hidden.clone()], DType::Nvfp4E2m1),
            hidden,
            path,
        }
    }

    /// addends are the terms of the residual stream not yet added; returns [residual, attention output, MLP output] after this layer.
    fn layer(&self, layer: &Layer, addends: &[Tensor]) -> Vec<Tensor> {
        // The first layer has only the embedding, the residual itself. GDN's beta/gate projection reads bf16, the others read fp8.
        let sums = addends.len() > 1;
        let stores = MultiAddNormStores { sum: sums, normed: matches!(layer.mixer, Mixer::Gdn(_)), fp8: true };
        let input = op::multi_add_rms_norm("input_norm", addends, layer.input_norm, stores);
        let residual = input.sum.unwrap_or(addends[0]);
        let quantized = input.fp8.expect("the fp8 output was requested");
        let mixed = match &layer.mixer {
            Mixer::Gdn(gdn) => gdn.forward(input.normed.expect("GDN requested the bf16 output"), quantized),
            Mixer::Gqa(gqa) => gqa.forward(quantized),
        };
        let stores = MultiAddNormStores { sum: false, normed: true, fp8: false };
        let normed = op::multi_add_rms_norm("post_attention_norm", &[residual, mixed], layer.post_attention_norm, stores).normed.expect("the bf16 output was requested");
        vec![residual, mixed, layer.mlp.forward(normed)]
    }

    #[program("forward")]
    fn forward(&self) {
        let embedded = dsl::input_port("token_embeddings", vec![Extent::BatchRows(RowCountSource::PaddedTokens), Extent::Fixed(self.hidden.clone())], ACTIVATION, false);
        dsl::omitted_launch("embedding", &[embedded], "looks the token ids up in the embedding table and writes this port; the lookup is not recorded");
        let mut addends = vec![embedded];
        for (index, layer) in self.layers.iter().enumerate() {
            addends = dsl::in_layer(index, || self.layer(layer, &addends));
        }
        let stores = MultiAddNormStores { sum: false, normed: true, fp8: false };
        let normed = op::multi_add_rms_norm("final_norm", &addends, self.final_norm, stores).normed.expect("the bf16 output was requested");
        let last_tokens = op::indexed_row_copy("logits_select", normed, RowCountSource::Requests, "index_select", RowCopyOutput::New);
        dsl::output_port("logits", vec![nvfp4_linear("lm_head", last_tokens, self.lm_head, self.path)]);
    }
}

/// Pads to the capture size and computes the row counts of each GDN and attention path.
fn deployment_batch(batch: IterationBatch, capture_sizes: &[u32]) -> IterationBatch {
    let batch = batch.with_graph_padding(capture_sizes);
    let (tokens, padded, decodes) = (batch.token_count, batch.padded_token_count, batch.decode_request_count());
    let (prefills, prefill_tokens) = (batch.request_count - decodes, batch.prefill_token_count());
    let (only_decode, mixed) = (prefills == 0, prefills > 0 && decodes > 0);
    batch
        .with_row_count("core_rows", if only_decode { padded } else { tokens })
        .with_row_count("packed_decodes", if only_decode { decodes } else { 0 })
        .with_row_count("mixed_decodes", if mixed { decodes } else { 0 })
        .with_row_count("mixed_rows", if mixed { tokens } else { 0 })
        .with_row_count("prefill_requests", prefills)
        .with_row_count("prefill_tokens", prefill_tokens)
        .with_row_count("decode_attention_rows", if only_decode { padded } else { decodes })
        .with_flag(IS_MIXED, mixed)
}

pub fn build(model_name: String, model: &Qwen35ModelCfg, parallel: &Qwen35VllmParallel, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
    if model.precisions != PRECISIONS {
        return Err(BuildError::FitFailed { kind: MODEL_KIND, reason: format!("linear layer precisions {:?} are not the modeled combination {PRECISIONS:?}", model.precisions) });
    }
    let path = KernelPath::of(&parallel.gpu_name)?;
    let capture_sizes = sorted_capture_sizes(&parallel.cudagraph_capture_sizes);
    let graph_tokens = capture_sizes.last().copied().unwrap_or(0);
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(PROVIDED_ROW_COUNTS);
        Qwen35::new(model, path, graph_tokens).forward();
    });
    let forward = CompiledProgram::build(&recording, "forward", &model_name, LayerFolding::AllIdentical, &backend_defaults(model, path), bridge)?;
    let max_model_len = parallel.max_model_len;
    Ok(UnisonIterwiseModel {
        name: model_name,
        forward,
        batch_rule: Box::new(move |input| Ok(deployment_batch(single_group(input, max_model_len)?, &capture_sizes))),
        kv_cache_layout: kv_cache_layout(model),
        weight_layout: None,
        gpus_per_replica: 1,
        attention_dp_groups: 1,
        logs_decode_kv_lens: false,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use serde_json::{json, Value};

    use super::*;
    use model_testing::test_support::{
        assert_refuses_bad_steps, call_configs, call_inputs, call_ran, config_file, contexts, group, iteration, missing_profile_rows, print_eval_time, Evaluated,
    };

    const MAX_MODEL_LEN: u32 = 131_072;

    /// The public preset's deployment of a checkpoint.
    fn build_config(config: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
        build_on("NVIDIA B200", config, bridge)
    }

    fn build_on(gpu: &str, config: &str, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
        let parallel = Qwen35VllmParallel { max_model_len: MAX_MODEL_LEN, gpu_name: gpu.into(), cudagraph_capture_sizes: capture_sizes() };
        build("qwen35".into(), &Qwen35ModelCfg::from_json(&config_file(config)).unwrap(), &parallel, bridge)
    }

    fn capture_sizes() -> Vec<u32> {
        [1, 2, 4].into_iter().chain((8..=256).step_by(8)).chain((272..=2048).step_by(16)).collect()
    }

    /// The kernel shapes the Qwen3.8-27B capture runs (they are the profiled rows).
    #[test]
    fn shapes_match_the_capture() {
        let model = build_config("qwen3_8_27b_nvfp4.json", &PerfApiBridge::structure_only()).unwrap();
        let shapes = |call: &str, fields: &[&str]| call_configs(model.forward.tree(), call, fields);
        let sorted = |rows: Value| rows.as_array().unwrap().iter().map(Value::to_string).collect::<BTreeSet<_>>();
        // The capture's five norms: each stores only what its readers read. The first layer has no residual to add; a GDN layer also
        // reads the bf16 row (its beta/gate projection is bf16), a GQA layer only the FP8 one.
        let norm = ["num_addends", "store_sum", "store_normed", "store_fp8"];
        assert_eq!(sorted(shapes("input_norm", &norm)), sorted(json!([[1, false, true, true], [3, true, true, true], [3, true, false, true]])));
        assert_eq!(shapes("post_attention_norm", &norm), json!([[2, false, true, false]]));
        assert_eq!(shapes("final_norm", &norm), json!([[3, false, true, false]]));
        assert_eq!(shapes("lm_head", &["n", "k", "dtype"]), json!([[248320, 5120, "nvfp4_e2m1"]]));

        // GDN: q and k 16 x 128, v and z 48 x 128; the state is 48 x 128 x 128.
        assert_eq!(shapes("gdn.qkvz_proj", &["n", "k"]), json!([[16384, 5120]]));
        assert_eq!(shapes("gdn.ba_proj", &["n", "k"]), json!([[96, 5120]]));
        assert_eq!(shapes("gdn.out_proj", &["n", "k"]), json!([[5120, 6144]]));
        assert_eq!(shapes("gdn.prefill.causal_conv", &["channels"]), json!([[10240]]));
        assert_eq!(shapes("gdn.state_gather", &["row_elements"]), json!([[786_432]]));
        assert_eq!(shapes("gdn.out_quant", &["hidden_dim"]), json!([[6144]]));
        assert_eq!(shapes("gdn.core_output_zero", &["output_bytes_per_token"]), json!([[12288]]));
        assert_eq!(shapes("gdn.decode_qkv_cat", &["input_bytes_per_token"]), json!([[20480]]));

        // GQA: 24 query heads, 4 KV heads and the output gate, 256 wide.
        assert_eq!(shapes("gqa.qkv_proj", &["n", "k"]), json!([[14336, 5120]]));
        assert_eq!(shapes("gqa.o_proj", &["n", "k"]), json!([[5120, 6144]]));
        assert_eq!(shapes("gqa.query_quant", &["hidden_dim", "gated"]), json!([[6144, false]]));
        assert_eq!(shapes("gqa.gate_quant", &["hidden_dim", "gated"]), json!([[6144, true]]));
        assert_eq!(shapes("gqa.decode_attention", &["q_dtype"]), json!([["fp8_e4m3"]]));
    }

    /// Qwen3.6-27B is all bf16; this network runs the NVFP4 checkpoint's kernels.
    #[test]
    fn an_unmodeled_precision_mix_is_refused() {
        assert!(matches!(build_config("qwen3_6_27b.json", &PerfApiBridge::structure_only()), Err(BuildError::FitFailed { .. })));
    }

    /// The padded rows of a FULL graph exit the recurrence on PAD_SLOT_ID; the core's output buffer is still copied at the padded rows.
    #[test]
    fn a_full_graph_decode_prices_the_packed_core_at_the_real_rows() {
        let model = build_config("qwen3_8_27b_nvfp4.json", &PerfApiBridge::structure_only().answering_misses()).unwrap();
        let input = iteration(1, &[group(&[], &[400; 5])]);
        let batch = (model.batch_rule)(&input).unwrap();
        assert_eq!([PACKED_DECODES, CORE_ROWS, MIXED_DECODES, PREFILL_REQUESTS].map(|rows| batch.resolve_row_count(rows)), [5, 8, 0, 0]);
        assert_eq!(batch.padded_token_count, 8);
        let evaluated = Evaluated::iterwise(&model, model.forward.tree().clone(), &input);
        assert!(call_inputs(&evaluated, "gdn.decode.recurrent", "batch_size").iter().all(|rows| rows == 5));
        assert!(!call_ran(&evaluated, "gdn.prefill.causal_conv") && !call_ran(&evaluated, "gdn.mixed_decode_recurrent"));
    }

    /// The piecewise graph pads only the rows inside the graph; the decode rows go through the prefill convolution, one token each.
    #[test]
    fn a_mixed_step_convolves_the_decode_rows_with_the_prefills() {
        let model = build_config("qwen3_8_27b_nvfp4.json", &PerfApiBridge::structure_only().answering_misses()).unwrap();
        let input = iteration(1, &[group(&[(0, 629), (0, 805)], &[400; 4])]);
        let batch = (model.batch_rule)(&input).unwrap();
        assert_eq!([PACKED_DECODES, MIXED_DECODES, PREFILL_REQUESTS, PREFILL_TOKENS].map(|rows| batch.resolve_row_count(rows)), [0, 4, 2, 629 + 805]);
        assert_eq!([MIXED_ROWS, CORE_ROWS].map(|rows| batch.resolve_row_count(rows)), [1438, 1438]);
        assert_eq!(batch.padded_token_count, 1440);
        let evaluated = Evaluated::iterwise(&model, model.forward.tree().clone(), &input);
        assert!(call_ran(&evaluated, "gdn.prefill.causal_conv") && !call_ran(&evaluated, "gdn.decode.recurrent"));
        let inputs = |call: &str, field: &str| call_inputs(&evaluated, call, field).into_iter().map(|value| value.to_string()).collect::<BTreeSet<_>>();
        assert_eq!(inputs("gdn.prefill.causal_conv", "sequence_lengths"), BTreeSet::from(["[629,805]".to_string()]));
        assert_eq!(inputs("gdn.prefill.causal_conv", "decode_rows"), BTreeSet::from(["4".to_string()]));
        assert_eq!(inputs("gdn.mixed_decode_recurrent", "batch_size"), BTreeSet::from(["4".to_string()]));
    }

    /// The launches the export lists: attention of each kind only with requests of that kind.
    #[test]
    fn attention_launches_only_with_its_requests() {
        let model = build_config("qwen3_8_27b_nvfp4.json", &PerfApiBridge::structure_only()).unwrap();
        for (prefills, decodes) in [(&[][..], &[100][..]), (&[(0, 64)], &[]), (&[(0, 64)], &[100])] {
            let batch = (model.batch_rule)(&iteration(1, &[group(prefills, decodes)])).unwrap();
            let launches = model.forward.slot_launches(&batch);
            let launched = |call: &str| {
                let slots = model.forward.tree().slots.iter().zip(&launches).filter(|(slot, _)| slot.name.ends_with(call));
                slots.map(|(_, launches)| launches.is_some()).collect::<BTreeSet<_>>()
            };
            assert_eq!(launched("gqa.prefill_attention"), BTreeSet::from([!prefills.is_empty()]), "{prefills:?} {decodes:?}");
            assert_eq!(launched("gqa.decode_attention"), BTreeSet::from([!decodes.is_empty()]), "{prefills:?} {decodes:?}");
        }
    }

    /// Hopper has no NVFP4 arithmetic and no trtllm-gen attention: a linear takes the bf16 activation as it is, and one FlashAttention 3
    /// call covers the prompt chunk and the decode requests, decodes first.
    #[test]
    fn sm90_runs_marlin_cutlass_and_one_attention_call_per_step() {
        let calls = |model: &UnisonIterwiseModel| model.forward.tree().slots.iter().map(|slot| slot.name.trim_start_matches("qwen35.").to_string()).collect::<BTreeSet<_>>();
        let b200 = build_config("qwen3_8_27b_nvfp4.json", &PerfApiBridge::structure_only()).unwrap();
        assert_eq!(call_configs(b200.forward.tree(), "gqa.kv_append", &["block_size", "backends"]), json!([[16, ["vllm_cuda"]]]));
        let sm100 = calls(&b200);
        for gpu in ["NVIDIA H100", "NVIDIA H200"] {
            let model = build_on(gpu, "qwen3_8_27b_nvfp4.json", &PerfApiBridge::structure_only().answering_misses()).unwrap();
            let sm90 = calls(&model);
            let only = |left: &BTreeSet<String>, right: &BTreeSet<String>| left.difference(right).cloned().collect::<Vec<_>>();
            assert_eq!(only(&sm90, &sm100), ["gqa.attention"]);
            assert_eq!(only(&sm100, &sm90), ["gqa.decode_attention", "gqa.prefill_attention", "lm_head_input_quant", "mlp.down_input_quant", "mlp.gate_up_input_quant"]);
            let backends = |call: &str| call_configs(model.forward.tree(), call, &["backends"]);
            assert_eq!(backends("gqa.o_proj"), json!([[["vllm_cutlass_fp8_tensor"]]]));
            for call in ["mlp.gate_up", "mlp.down", "lm_head"] {
                assert_eq!(backends(call), json!([[["vllm_marlin_nvfp4"]]]), "{call}");
            }
            // One page holds a GDN layer's state: 1568 tokens, as the engine logs. The append and the attention share the view.
            assert_eq!(call_configs(model.forward.tree(), "gqa.kv_append", &["block_size", "backends"]), json!([[1568, ["vllm_cuda_packed_kv"]]]));
            assert_eq!(call_configs(model.forward.tree(), "gqa.attention", &["page_size", "graph_tokens", "q_dtype"]), json!([[1568, 2048, "fp8_e4m3"]]));
            let evaluated = Evaluated::iterwise(&model, model.forward.tree().clone(), &iteration(1, &[group(&[(0, 629)], &[400, 500])]));
            assert_eq!(call_inputs(&evaluated, "gqa.attention", "query_context_pairs")[0], json!([[1, 400], [1, 500], [629, 629]]));
        }
    }

    #[test]
    fn a_gpu_without_a_kernel_path_is_refused() {
        for gpu in ["NVIDIA A100", "NVIDIA RTX PRO 9000", "no such GPU"] {
            let built = build_on(gpu, "qwen3_8_27b_nvfp4.json", &PerfApiBridge::structure_only());
            assert!(matches!(built, Err(BuildError::FitFailed { .. })), "{gpu}");
        }
    }

    #[test]
    fn refuses_bad_steps() {
        assert_refuses_bad_steps(&build_config("qwen3_8_27b_nvfp4.json", &PerfApiBridge::structure_only()).unwrap(), MAX_MODEL_LEN);
    }

    #[test]
    #[ignore = "needs profile.db and the Python perf_api"]
    fn qwen35_missing_profile_rows() {
        println!("public deployment, missing rows: {:?}", missing_profile_rows(|bridge| drop(build_config("qwen3_8_27b_nvfp4.json", bridge))));
    }

    #[test]
    #[ignore = "timing; run with --release"]
    fn qwen35_eval_time() {
        let batches = [("decode", vec![group(&[], &contexts(37, 900))]), ("mixed", vec![group(&[(4096, 700), (0, 90)], &contexts(24, 1000))])];
        print_eval_time(&build_config("qwen3_8_27b_nvfp4.json", &PerfApiBridge::new().unwrap()).unwrap(), &batches);
    }
}
