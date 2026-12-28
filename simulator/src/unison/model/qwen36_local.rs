//! Qwen3.6-35B-A3B-FP8 on vLLM, one GPU: of every 4 layers, 3 are Gated DeltaNet (GDN) and 1 is output-gated GQA; every FFN is routed
//! experts plus a shared expert with a sigmoid gate.
//!
//! Each norm and the residual addition before it are one kernel. Everything is eager, without padding.

pub mod config;

use crate::unison::model::qwen36_local::config::{Qwen36LocalParallel, Qwen36ModelCfg, kv_cache_layout};
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    ElementwiseSpec, FlashinferAttnDecodeSpec, FlashinferAttnPrefillSpec, Fp8PerTokenGroupQuantSpec, GdnCausalConvDecodeSpec, GdnCausalConvPrefillSpec,
    GdnChunkDeltaRuleSpec, GdnGatedRmsNormSpec, GdnPrefillPostConvSpec, GdnRecurrentDecodeSpec, KvCacheAppendSpec, MoeAlignBlockSizeSpec, MoeFinalizeRoutingSpec,
    MoeFusedTopkSpec, ResidualRmsNormSpec, RmsNormSpec, SingleGemmSpec, VllmFusedMoeSpec,
};
use crate::timing::routing::RoutingDistribution;
use crate::timing::{BackendDefaults, BuildError, Dim, PerfApiBridge};
use crate::unison::batch::{BatchPredicate, IterationBatch, RequestSet, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, program, Extent, Tensor};
use crate::unison::model::gqa_blocks::{paged_kv_cache, Linear};
use crate::unison::model::iterwise::{single_group, UnisonIterwiseModel};
use crate::unison::op::{self, AttentionHeads, ExpertLoad, FusedMoeLaunch, GdnHeads, GdnState, ShortConvWeight};

const ROWS: RowCountSource = RowCountSource::Tokens;
/// The expert weights have one scale per 128×128 block.
const WEIGHT_BLOCK: u32 = 128;
/// The recurrent state is moved in units of 4 KiB.
const STATE_UNIT_BYTES: u32 = 4096;
/// Below this many tokens the alignment indices are computed on the CPU and no kernel launches.
const ALIGNMENT_MIN_TOKENS: u32 = 9;

// Row counts the deployment computes per batch (see DeploymentRows).
const DECODES: RowCountSource = RowCountSource::Named("decodes");
/// Recurrent state in units of STATE_UNIT_BYTES: of all prefill requests, and of those without a prefix (to be zeroed).
const PREFILL_STATE_UNITS: RowCountSource = RowCountSource::Named("prefill_state_units");
const FRESH_STATE_UNITS: RowCountSource = RowCountSource::Named("fresh_state_units");
/// Rows copied from the recurrence output into core_output: in a mixed batch prefill and decode each copy the whole range.
const CORE_COPY_ROWS: RowCountSource = RowCountSource::Named("core_copy_rows");
/// (token, expert) rows; the gate‖up quantize handles at most as many rows as there are tokens.
const ROUTED_ROWS: RowCountSource = RowCountSource::Named("routed_rows");
const GATE_UP_QUANT_ROWS: RowCountSource = RowCountSource::Named("gate_up_quant_rows");
/// Rows of the activation kernel: the sum of the shares, rounded up once instead of per expert.
const ACTIVATION_ROWS: RowCountSource = RowCountSource::Named("activation_rows");
/// Row counts the batches built here give (some only the named batch they are counted on).
const PROVIDED_ROW_COUNTS: &[RowCountSource] = &[
    DECODES, PREFILL_STATE_UNITS, FRESH_STATE_UNITS, CORE_COPY_ROWS, ROUTED_ROWS, GATE_UP_QUANT_ROWS, ACTIVATION_ROWS,
];
const HAS_DECODE: &str = "has_decode";

/// Default candidate backends of every kernel.
fn backend_defaults() -> BackendDefaults {
    BackendDefaults::new()
        .kind::<ElementwiseSpec>(&["triton"])
        .kind::<ResidualRmsNormSpec>(&["vllm_cuda"])
        .kind::<RmsNormSpec>(&["flashinfer"])
        .kind::<Fp8PerTokenGroupQuantSpec>(&["vllm_cuda"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["deepgemm"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear"])
        .kind::<GdnCausalConvPrefillSpec>(&["vllm_triton"])
        .kind::<GdnPrefillPostConvSpec>(&["vllm_triton"])
        .kind::<GdnChunkDeltaRuleSpec>(&["flashinfer"])
        .kind::<GdnCausalConvDecodeSpec>(&["vllm_triton"])
        .kind::<GdnRecurrentDecodeSpec>(&["vllm_triton"])
        .kind::<GdnGatedRmsNormSpec>(&["vllm_triton"])
        .kind::<FlashinferAttnPrefillSpec>(&["fa2", "fa3"])
        .kind::<FlashinferAttnDecodeSpec>(&["fa2", "fa3"])
        .kind::<KvCacheAppendSpec>(&["vllm_cuda"])
        .kind::<MoeFusedTopkSpec>(&["vllm_cuda"])
        .kind::<MoeAlignBlockSizeSpec>(&["vllm_cuda"])
        .kind::<VllmFusedMoeSpec>(&["vllm_triton"])
        .kind::<MoeFinalizeRoutingSpec>(&["flashinfer_trtllm"])
        .call("moe.shared_gate_sigmoid", &["torch"])
        .call("moe.apply_shared_gate", &["torch"])
}

struct Qwen36 {
    hidden: Dim,
    activation: DType,
    embedding: Tensor,
    layers: Vec<Layer>,
    final_norm: Tensor,
    lm_head: Linear,
}

struct Layer {
    input_norm: Tensor,
    mixer: Mixer,
    post_attention_norm: Tensor,
    moe: MoeBlock,
}

enum Mixer {
    Gdn(GatedDeltaNet),
    Gqa(GatedAttention),
}

struct GatedDeltaNet {
    qkvz_proj: Linear,
    beta_gate_proj: Linear,
    out_proj: Linear,
    output_norm: Tensor,
    conv: ShortConvWeight,
    heads: GdnHeads,
    state: GdnState,
    conv_kernel_size: Dim,
}

impl GatedDeltaNet {
    fn new(layer: u32, model: &Qwen36ModelCfg) -> Self {
        let heads = GdnHeads {
            key_heads: model.linear_num_key_heads.clone(),
            value_heads: model.linear_num_value_heads.clone(),
            key_head_dim: model.linear_key_head_dim.clone(),
            value_head_dim: model.linear_value_head_dim.clone(),
        };
        let state = |name: &str, row: Vec<Dim>, dtype| {
            let shape = [Extent::BatchRows(RowCountSource::Requests)].into_iter().chain(row.into_iter().map(Extent::Fixed)).collect();
            dsl::request_state(&format!("layers.{layer}.gdn.{name}"), shape, dtype)
        };
        GatedDeltaNet {
            qkvz_proj: Linear::new(&format!("layers.{layer}.gdn.qkvz_proj"), heads.conv_channels() + heads.value_width(), model.hidden.clone(), DType::Fp8E4m3),
            beta_gate_proj: Linear::new(&format!("layers.{layer}.gdn.ba_proj"), 2 * heads.value_heads.clone(), model.hidden.clone(), model.activation_dtype),
            out_proj: Linear::new(&format!("layers.{layer}.gdn.out_proj"), model.hidden.clone(), heads.value_width(), DType::Fp8E4m3),
            output_norm: dsl::parameter(&format!("layers.{layer}.gdn.output_norm.weight"), vec![heads.value_head_dim.clone()], model.activation_dtype),
            state: GdnState {
                conv: state("conv_state", vec![heads.conv_channels(), (model.linear_conv_kernel_dim.get() - 1).into()], model.conv_state_dtype),
                recurrent: state("recurrent_state", vec![heads.value_heads.clone(), heads.key_head_dim.clone(), heads.value_head_dim.clone()], model.ssm_state_dtype),
            },
            conv: ShortConvWeight::declare(&format!("layers.{layer}.gdn"), heads.conv_channels(), model.linear_conv_kernel_dim.clone(), model.activation_dtype, None, true),
            heads,
            conv_kernel_size: model.linear_conv_kernel_dim.clone(),
        }
    }

    fn forward(&self, normed: Tensor) -> Tensor {
        let (dtype, value_width, value_heads) = (normed.dtype(), self.heads.value_width(), self.heads.value_heads.clone());
        let value_bytes = value_width.clone() * dtype.size_bytes();
        let qkvz = self.qkvz_proj.forward("gdn.qkvz_proj", normed);
        dsl::define_parts(qkvz, &[("qkv", self.heads.conv_channels()), ("z", value_width.clone())]);
        let qkv = dsl::part(qkvz, "qkv");
        let beta_gate = self.beta_gate_proj.forward("gdn.ba_proj", normed);
        dsl::define_parts(beta_gate, &[("beta", value_heads.clone()), ("gate", value_heads.clone())]);
        for name in ["beta", "gate"] {
            op::elementwise(&format!("gdn.split.{name}"), &[dsl::part(beta_gate, name)], vec![value_heads.clone()], dtype);
        }
        let core_output = op::elementwise_with_bytes("gdn.core_output_zero", &[], ROWS, 0.into(), value_bytes.clone(), value_width.clone(), dtype);

        // Recurrent state: gathered for prefill requests, zeroed for new ones, scattered back; decode kernels update it in place.
        let has_prefill = BatchPredicate::has_prefill();
        dsl::when(&has_prefill, || self.move_state("gdn.state_gather", PREFILL_STATE_UNITS, STATE_UNIT_BYTES));
        dsl::when(&BatchPredicate::row_count_at_most(FRESH_STATE_UNITS, 0).negated(), || self.move_state("gdn.state_zero", FRESH_STATE_UNITS, 0));
        let prefilled = op::gdn_prefill("gdn.prefill", qkv, &self.conv, beta_gate, self.state, &self.heads, self.conv_kernel_size.clone(), false);
        dsl::when(&has_prefill, || self.move_state("gdn.state_scatter", PREFILL_STATE_UNITS, STATE_UNIT_BYTES));
        let decoded = dsl::when(&BatchPredicate::flag(HAS_DECODE), || {
            let [qkv, beta_gate] = [(qkv, "decode_qkv"), (beta_gate, "decode_beta_gate")].map(|(tensor, name)| dsl::view_with_rows(tensor, DECODES, &format!("gdn.{name}")));
            let convolved = op::gdn_causal_conv_decode("gdn.decode.causal_conv", qkv, &self.conv, self.state.conv, self.conv_kernel_size.clone(), None);
            op::gdn_recurrent_decode("gdn.decode.recurrent", convolved, beta_gate, self.state.recurrent, &self.heads, None)
        });
        // Without decode requests only the prefill rows are copied.
        let decoded = dsl::select(&BatchPredicate::flag(HAS_DECODE), decoded, dsl::view_with_rows(prefilled, DECODES, "gdn.no_decode_rows"), "gdn.decoded_or_none");
        op::elementwise_with_bytes("gdn.core_output_copy", &[prefilled, decoded], CORE_COPY_ROWS, value_bytes.clone(), value_bytes, value_width, dtype);

        // The copy above fills the zeroed core_output.
        let gated = op::gdn_gated_rms_norm("gdn.gated_norm", core_output, dsl::part(qkvz, "z"), self.output_norm);
        self.out_proj.forward("gdn.out_proj", gated)
    }

    /// Moves `units` units of recurrent state; read_bytes is what each unit reads, 0 when zeroing.
    fn move_state(&self, name: &str, units: RowCountSource, read_bytes: u32) {
        let unit_elements = Dim::from(STATE_UNIT_BYTES / self.state.recurrent.dtype().size_bytes());
        op::elementwise_with_bytes(name, &[self.state.recurrent], units, read_bytes.into(), STATE_UNIT_BYTES.into(), unit_elements, self.state.recurrent.dtype());
    }
}

/// Output-gated GQA: the QKV projection also yields a query-wide gate; QK norm, partial RoPE and the gate are separate kernels.
struct GatedAttention {
    qkv_gate_proj: Linear,
    query_norm: Tensor,
    key_norm: Tensor,
    out_proj: Linear,
    heads: AttentionHeads,
    rope_dim: Dim,
}

impl GatedAttention {
    fn new(layer: u32, model: &Qwen36ModelCfg) -> Self {
        let heads = AttentionHeads { query_heads: model.num_qo_heads.clone(), kv_heads: model.num_kv_heads.clone(), head_dim: model.head_dim.clone() };
        let (query_width, kv_width) = (heads.query_heads.clone() * heads.head_dim.clone(), heads.kv_heads.clone() * heads.head_dim.clone());
        let norm = |name: &str| dsl::parameter(&format!("layers.{layer}.gqa.{name}.weight"), vec![model.head_dim.clone()], model.activation_dtype);
        GatedAttention {
            qkv_gate_proj: Linear::new(&format!("layers.{layer}.gqa.qkv_gate_proj"), 2 * query_width.clone() + 2 * kv_width, model.hidden.clone(), DType::Fp8E4m3),
            query_norm: norm("query_norm"),
            key_norm: norm("key_norm"),
            out_proj: Linear::new(&format!("layers.{layer}.gqa.out_proj"), model.hidden.clone(), query_width, DType::Fp8E4m3),
            heads,
            rope_dim: model.rope_dim.clone(),
        }
    }

    fn forward(&self, normed: Tensor) -> Tensor {
        let AttentionHeads { query_heads, kv_heads, head_dim } = &self.heads;
        let (query_width, kv_width) = (query_heads.clone() * head_dim.clone(), kv_heads.clone() * head_dim.clone());
        let dtype = normed.dtype();
        let packed = self.qkv_gate_proj.forward("gqa.qkv_gate_proj", normed);
        dsl::define_parts(packed, &[("query", query_width.clone()), ("gate", query_width.clone()), ("key", kv_width.clone()), ("value", kv_width.clone())]);
        let query = op::per_head_rms_norm("gqa.query_norm", dsl::part(packed, "query"), self.query_norm);
        let key = op::per_head_rms_norm("gqa.key_norm", dsl::part(packed, "key"), self.key_norm);
        // RoPE reads and writes only the rotated dimensions of each head.
        let rotated_bytes = (query_heads.clone() + kv_heads.clone()) * self.rope_dim.clone() * dtype.size_bytes();
        let rotated = op::elementwise_with_bytes("gqa.partial_rope", &[query, key], ROWS, rotated_bytes.clone(), rotated_bytes, query_width.clone() + kv_width.clone(), dtype);
        dsl::define_parts(rotated, &[("query", query_width.clone()), ("key", kv_width)]);
        let attention = op::attention("gqa.attention", dsl::part(rotated, "query"), dsl::part(rotated, "key"), dsl::part(packed, "value"), &self.heads, &paged_kv_cache(dtype), RequestSet::All);
        let gated = op::elementwise("gqa.output_gate", &[attention, dsl::part(packed, "gate")], vec![query_width], dtype);
        self.out_proj.forward("gqa.out_proj", gated)
    }
}

/// The router selects experts, the routed experts run grouped by expert, and the shared expert runs on every token and is multiplied by
/// a sigmoid gate. The two parts run one after the other.
struct MoeBlock {
    router: Linear,
    routed_gate_up: Tensor,
    routed_down: Tensor,
    load: ExpertLoad,
    alignment_block_size: u32,
    shared_gate_up: Linear,
    shared_down: Linear,
    shared_width: Dim,
    shared_gate: Linear,
}

impl MoeBlock {
    fn new(layer: u32, model: &Qwen36ModelCfg, expert_ppm: &[u32]) -> Self {
        let linear = |name: &str, output_width: Dim, input_width: Dim, dtype| Linear::new(&format!("layers.{layer}.moe.{name}"), output_width, input_width, dtype);
        let expert_weight = |name: &str, rows: Dim, columns: Dim| dsl::parameter(&format!("layers.{layer}.moe.routed.{name}.weight"), vec![model.num_experts.clone(), rows, columns], DType::Fp8E4m3);
        let shared_width = Dim::from(model.num_shared_experts) * model.shared_intermediate.clone();
        MoeBlock {
            router: linear("router", model.num_experts.clone(), model.hidden.clone(), model.activation_dtype),
            routed_gate_up: expert_weight("gate_up", 2 * model.moe_intermediate.clone(), model.hidden.clone()),
            routed_down: expert_weight("down", model.hidden.clone(), model.moe_intermediate.clone()),
            load: ExpertLoad { local_ppm: expert_ppm.to_vec(), experts_per_token: model.top_k, token_rows: ROWS, routed_rows: ROUTED_ROWS },
            alignment_block_size: model.alignment_block_size,
            shared_gate_up: linear("shared.gate_up", 2 * shared_width.clone(), model.hidden.clone(), DType::Fp8E4m3),
            shared_down: linear("shared.down", model.hidden.clone(), shared_width.clone(), DType::Fp8E4m3),
            shared_width,
            shared_gate: linear("shared_gate", 1.into(), model.hidden.clone(), model.activation_dtype),
        }
    }

    fn forward(&self, normed: Tensor) -> Tensor {
        let logits = self.router.forward("moe.router", normed);
        let expert_ids = dsl::part(op::moe_fused_topk("moe.topk", logits, self.load.experts_per_token, logits.dtype()), "expert_ids");
        dsl::when(&BatchPredicate::row_count_at_most(ROWS, ALIGNMENT_MIN_TOKENS - 1).negated(), || {
            op::moe_align_block_size("moe.align_block_size", expert_ids, logits.last_dim(), op::ExpertBlockRows::Fixed(self.alignment_block_size))
        });
        let expert_output = self.routed_experts(normed);
        let shared = self.shared_expert(normed);
        let routed = op::moe_finalize_routing("moe.finalize_routing", expert_output, &self.load);
        op::elementwise("moe.shared_routed_add", &[shared, routed], vec![normed.last_dim()], normed.dtype())
    }

    /// Returns the expert output [routed_rows, hidden], not yet summed back to tokens.
    fn routed_experts(&self, normed: Tensor) -> Tensor {
        let quantize = |name: &str, input: Tensor| op::fp8_per_token_group_quant(name, input, WEIGHT_BLOCK, "ue8m0_column_major");
        let input = quantize("moe.routed.gate_up.input_quant", dsl::view_with_rows(normed, GATE_UP_QUANT_ROWS, "moe.routed.quantized_rows"));
        let gate_up = op::vllm_fused_moe("moe.routed.gate_up.gemm", input, self.routed_gate_up, &self.load, FusedMoeLaunch::GateUp, WEIGHT_BLOCK);
        let width = self.routed_down.last_dim();
        let activated = op::elementwise("moe.routed.act_and_mul", &[dsl::view_with_rows(gate_up, ACTIVATION_ROWS, "moe.routed.activation_input")], vec![width], normed.dtype());
        let activated = quantize("moe.routed.down.input_quant", dsl::view_with_rows(activated, ROUTED_ROWS, "moe.routed.activated"));
        op::vllm_fused_moe("moe.routed.down.gemm", activated, self.routed_down, &self.load, FusedMoeLaunch::Down, WEIGHT_BLOCK)
    }

    fn shared_expert(&self, normed: Tensor) -> Tensor {
        let dtype = normed.dtype();
        let gate_up = self.shared_gate_up.forward("moe.shared.gate_up", normed);
        let activated = op::elementwise("moe.shared.act_and_mul", &[gate_up], vec![self.shared_width.clone()], dtype);
        let output = self.shared_down.forward("moe.shared.down", activated);
        let gate = self.shared_gate.forward("moe.shared_gate", normed);
        let gate = op::elementwise("moe.shared_gate_sigmoid", &[gate], vec![1.into()], dtype);
        op::elementwise("moe.apply_shared_gate", &[output, gate], vec![normed.last_dim()], dtype)
    }
}

impl Qwen36 {
    fn new(model: &Qwen36ModelCfg, expert_ppm: &[u32]) -> Self {
        let norm = |name: String| dsl::parameter(&name, vec![model.hidden.clone()], model.activation_dtype);
        Qwen36 {
            hidden: model.hidden.clone(),
            activation: model.activation_dtype,
            embedding: dsl::parameter("embedding.weight", vec![model.vocab_size.clone(), model.hidden.clone()], model.activation_dtype),
            layers: (0..model.num_layers).map(|layer| Layer {
                input_norm: norm(format!("layers.{layer}.input_norm.weight")),
                mixer: if layer % 4 == 3 { Mixer::Gqa(GatedAttention::new(layer, model)) } else { Mixer::Gdn(GatedDeltaNet::new(layer, model)) },
                post_attention_norm: norm(format!("layers.{layer}.post_attention_norm.weight")),
                moe: MoeBlock::new(layer, model, expert_ppm),
            }).collect(),
            final_norm: norm("final_norm.weight".to_string()),
            lm_head: Linear::new("lm_head", model.vocab_size.clone(), model.hidden.clone(), model.activation_dtype),
        }
    }

    #[program("forward")]
    fn forward(&self) {
        let hidden_bytes = self.hidden.clone() * self.activation.size_bytes();
        // Token ids are int64, declared as two Fp32 columns; the embedding counts them as 8 bytes.
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(ROWS), Extent::Fixed(Dim::lit(2))], DType::Fp32, false);
        let embedded = op::elementwise_with_bytes("embedding", &[token_ids, self.embedding], ROWS, hidden_bytes.clone() + 8, hidden_bytes, self.hidden.clone(), self.activation);
        // Each norm also adds a sublayer's output. The first layer has no previous sublayer but is modeled with the same kernel.
        let (mut residual, mut output) = (embedded, embedded);
        for (index, layer) in self.layers.iter().enumerate() {
            (residual, output) = dsl::in_layer(index, || {
                let normed = op::residual_rms_norm("input_add_norm", output, residual, layer.input_norm);
                let mixed = match &layer.mixer {
                    Mixer::Gdn(gdn) => gdn.forward(normed),
                    Mixer::Gqa(gqa) => gqa.forward(normed),
                };
                let normed = op::residual_rms_norm("post_attention_add_norm", mixed, residual, layer.post_attention_norm);
                (residual, layer.moe.forward(normed))
            });
        }
        let normed = op::residual_rms_norm("final_add_norm", output, residual, self.final_norm);
        dsl::omitted_launch("select_last_tokens", &[normed], "the engine copies each request's last row before lm_head; the copy is not recorded");
        let logits = self.lm_head.forward("lm_head", dsl::view_with_rows(normed, RowCountSource::Requests, "last_tokens"));
        dsl::output_port("logits", vec![logits]);
    }
}

/// Row counts the deployment computes per batch.
struct DeploymentRows {
    experts_per_token: u32,
    expert_ppm: Vec<u32>,
    state_units_per_request: u32,
}

impl DeploymentRows {
    fn apply(&self, batch: IterationBatch) -> IterationBatch {
        let (tokens, decodes) = (batch.token_count, batch.decode_request_count());
        let prefills = batch.request_count - decodes;
        let fresh = batch.prefill_chunk_pairs.iter().filter(|&&(prefix_tokens, _)| prefix_tokens == 0).count() as u32;
        let selections = tokens * self.experts_per_token;
        let routed: u32 = RoutingDistribution::to_per_expert_counts(selections, &self.expert_ppm).into_iter().sum();
        let ppm_sum: u64 = self.expert_ppm.iter().copied().map(u64::from).sum();
        batch
            .with_row_count("decodes", decodes)
            .with_row_count("prefill_state_units", prefills * self.state_units_per_request)
            .with_row_count("fresh_state_units", fresh * self.state_units_per_request)
            .with_row_count("core_copy_rows", if prefills > 0 && decodes > 0 { 2 * tokens } else { tokens })
            .with_row_count("routed_rows", routed)
            .with_row_count("gate_up_quant_rows", tokens.min(routed))
            .with_row_count("activation_rows", (u64::from(selections) * ppm_sum).div_ceil(1_000_000) as u32)
            .with_flag(HAS_DECODE, decodes > 0)
    }
}

pub fn build(model_name: String, model: &Qwen36ModelCfg, parallel: &Qwen36LocalParallel, routing: &RoutingDistribution, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
    let expert_ppm = routing.ppm();
    assert_eq!(expert_ppm.len(), model.num_experts.get() as usize, "路由分布的专家数应等于模型的专家数");
    let state_bytes = model.linear_num_value_heads.get() * model.linear_key_head_dim.get() * model.linear_value_head_dim.get() * model.ssm_state_dtype.size_bytes();
    assert_eq!(state_bytes % STATE_UNIT_BYTES, 0, "每请求递推状态 {state_bytes} 字节应是 {STATE_UNIT_BYTES} 的整数倍");
    let rows = DeploymentRows { experts_per_token: model.top_k, expert_ppm: expert_ppm.to_vec(), state_units_per_request: state_bytes / STATE_UNIT_BYTES };
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(PROVIDED_ROW_COUNTS);
        Qwen36::new(model, expert_ppm).forward();
    });
    let forward = CompiledProgram::build(&recording, "forward", &model_name, LayerFolding::AllIdentical, &backend_defaults(), bridge)?;
    Ok(UnisonIterwiseModel {
        name: model_name,
        forward,
        // The context length is not limited. There are no source ranks, and total_kv_len counts only the decode requests.
        batch_rule: Box::new(move |input| {
            let batch = single_group(input, u32::MAX)?;
            if !input.tokens_per_source_rank.is_empty() {
                return Err("单卡部署没有源 rank，tokens_per_source_rank 应为空".to_string());
            }
            let decode_context: u64 = input.groups[0].decode_kv_lens.iter().copied().map(u64::from).sum();
            if u64::from(input.groups[0].total_kv_len) != decode_context {
                return Err(format!("total_kv_len {} 应等于 decode 上下文之和 {decode_context}", input.groups[0].total_kv_len));
            }
            Ok(rows.apply(batch))
        }),
        kv_cache_layout: kv_cache_layout(model),
        weight_layout: None,
        gpus_per_replica: 1,
        attention_dp_groups: 1,
        logs_decode_kv_lens: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch_selector::routing::resolve_routing_source;
    use crate::arch_selector::config::{ModelSpec, RoutingKind};
    use crate::contract::ArchGroupInput;
    use crate::arch::qwen36_local as original;
    use crate::unison::model::arch_comparison::{config_file, contexts, group as unified_group, hub_file, missing_profile_rows, ComparedDeployment};
    use crate::unison::model::golden::Golden;

    fn compare(name: &str, num_layers: Option<u32>, routing: &RoutingDistribution, bridge: &PerfApiBridge) -> ComparedDeployment {
        let path = config_file("qwen3_6_35b_a3b_fp8.json");
        let spec = ModelSpec { model_config: path.to_str().unwrap().into(), num_layers, sim_num_layers: None, fp8: true, unison: false };
        let model = Qwen36ModelCfg::from_json(&path, &spec).unwrap();
        let parallel = Qwen36LocalParallel { gpu_name: "NVIDIA H200".into() };
        let before = original::build("qwen36".into(), original::resolve_configs(&original::build_configs(&model, &parallel, routing)), bridge).unwrap();
        let tree = before.cost_tree();
        ComparedDeployment::new(name, before, tree, build("qwen36".into(), &model, &parallel, routing, bridge).unwrap())
    }

    /// The public preset (measured expert popularity from a profile).
    fn public(bridge: &PerfApiBridge) -> ComparedDeployment {
        let path = hub_file("c3f5ecaab0bbff757c64864bf2ec24f5e1f76b5c/qwen36_35b_a3b_fp8/vllm/ctx8k_out1k/capture/20260818/popularity.json");
        let routing = resolve_routing_source(RoutingKind::Popularity, None, 256, 1, 40, 8, Some(&path)).unwrap();
        compare("公开部署 popularity", None, &routing, bridge)
    }

    /// total_kv_len counts only the decode requests in this deployment.
    fn group(prefills: &[(u32, u32)], decodes: &[u32]) -> ArchGroupInput {
        ArchGroupInput { total_kv_len: decodes.iter().sum(), ..unified_group(prefills, decodes) }
    }

    fn batches() -> Vec<(&'static str, Vec<ArchGroupInput>)> {
        vec![
            ("decode 37", vec![group(&[], &contexts(37, 900))]),
            ("decode 8（不对齐）", vec![group(&[], &contexts(8, 900))]),
            ("decode 9（开始对齐）", vec![group(&[], &contexts(9, 900))]),
            ("单 token", vec![group(&[], &[7])]),
            ("prefill，一个有前缀", vec![group(&[(0, 1500), (8192, 548)], &[])]),
            ("prefill，都有前缀", vec![group(&[(4096, 333)], &[])]),
            ("混合", vec![group(&[(4096, 700), (0, 90)], &contexts(24, 1000))]),
            ("只追加 1 个 token 的 prefill", vec![group(&[(6000, 1), (900, 1)], &contexts(9, 2000))]),
            ("短 append", vec![group(&[(6000, 1), (9000, 3)], &contexts(9, 2000))]),
        ]
    }

    /// Layer prefixes shorter than one period, whole periods, and with a remainder.
    #[test]
    fn kernels_and_layouts_match_original_arch() {
        let mut golden = Golden::open("qwen36_local/kernels_and_layouts_match_original_arch");
        let bridge = PerfApiBridge::structure_only();
        for num_layers in [Some(2), Some(4), Some(7), None] {
            compare(&format!("{num_layers:?} 层"), num_layers, &RoutingDistribution::uniform(256), &bridge).assert_same_structure(&mut golden);
        }
        golden.finish();
    }

    #[test]
    fn rejects_the_inputs_the_original_rejects() {
        let deployment = compare("全部层", None, &RoutingDistribution::uniform(256), &PerfApiBridge::structure_only());
        let good = deployment.batch(&[group(&[(0, 5)], &[9])]);
        let with_source_ranks = crate::contract::UnifiedArchInput { tokens_per_source_rank: vec![6], ..good.clone() };
        let bad = [group(&[], &[]), group(&[(3, 0)], &[]), group(&[], &[0]), unified_group(&[(0, 5)], &[9]), ArchGroupInput { batch_tokens: 7, ..group(&[(0, 5)], &[9]) }]
            .map(|group| deployment.batch(&[group])).into_iter().chain([with_source_ranks]);
        let mut golden = Golden::open("qwen36_local/rejects_the_inputs_the_original_rejects");
        deployment.assert_same_acceptance(&mut golden, &[good].into_iter().chain(bad).collect::<Vec<_>>());
        golden.finish();
    }

    #[test]
    #[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的 popularity"]
    fn qwen36_metrics_match_original_arch() {
        let mut golden = Golden::open("qwen36_local/qwen36_metrics_match_original_arch");
        public(&PerfApiBridge::new().unwrap()).assert_same_metrics(&mut golden, &batches());
        golden.finish();
    }

    #[test]
    #[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的 popularity"]
    fn qwen36_missing_profile_rows() {
        println!("公开部署缺行：{:?}", missing_profile_rows(|bridge| drop(public(bridge))));
    }

    #[test]
    #[ignore = "计时，用 --release"]
    fn qwen36_eval_time() {
        public(&PerfApiBridge::new().unwrap()).print_eval_time(&[&batches()[0], &batches()[6]]);
    }
}
