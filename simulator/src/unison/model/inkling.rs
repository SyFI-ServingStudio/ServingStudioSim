//! Inkling on the vLLM fork: attention with a relative position bias (sliding-window and global layers), a short convolution after QKV
//! and on every sublayer output, and an MoE of NVFP4 or bf16 routed experts plus sink experts that every token uses. The reduce-scatter,
//! short convolution, all-gather, residual add and next norm are one kernel (lamport), so there is no separate all-reduce or norm.

pub mod config;

use crate::unison::model::inkling::config::{InklingExpertPrecision, InklingModelCfg};
use crate::unison::model::inkling::config::{InklingExpertDemand, InklingVllmParallel, kv_cache_layout};
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::kernels::{
    AllReduceSpec, Bf16FusedMoeSpec, ElementwiseSpec, GemmFp32OutputSpec, MoeSinkGateSelectSpec, Nvfp4FusedMoeSpec, Nvfp4QuantSpec, RelBiasAttentionSpec,
    RsSconvAgResidualRmsNormSpec, SconvQkvrPrepSpec, SingleGemmSpec,
};
use crate::timing::{BackendDefaults, BuildError, Dim, PerfApiBridge};
use crate::unison::batch::{fits_capture, BatchPredicate, IterationBatch, RowCountSource};
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, program, AsyncStream, Extent, Tensor};
use crate::unison::model::iterwise::{is_uniform_decode, single_group, sorted_capture_sizes, with_uniform_decode_rows, UnisonIterwiseModel, UNIFORM_DECODE_ROWS};
use crate::unison::op::math::RoutingRule;
use crate::unison::op::{self, CommunicationGroup, ExpertRouting, ExpertWeights, GemmOutput, RelativeFeature, VarlenAttentionHeads, VarlenKvCache};

const ACTIVATION: DType = DType::Bf16;
const PAGE_SIZE: u32 = 32;
const NVFP4_GROUP: u32 = 16;
/// vLLM's default: the sink experts overlap the routed ones up to this many padded rows.
const SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: u32 = 256;
/// Small kernels launched per iteration for the global layers' log scaling factor (`compute_log_scaling_tau`).
const LOG_SCALING_TAU_LAUNCHES: u32 = 7;
/// The sink experts' aux stream. Measured overlap: over 3609 decode steps of the Inkling-Small-NVFP4 TP4 + EP4 diverse_100 capture,
/// the union of quantize, routed experts and sinks is 1.124x the longest one alone (→ 1/1.124). TP8 measures 1.061x, so there this
/// constant charges too much contention.
const SINK_STREAM: AsyncStream = AsyncStream { name: "sink_experts", overlap: 0.89 };
/// Set by the deployment: in this iteration the sink experts and the routed experts overlap on two streams.
const SINKS_ON_AUX_STREAM: &str = "sinks_on_aux_stream";

struct Inkling<'a> {
    model: &'a InklingModelCfg,
    hidden: Dim,
    tensor_parallel: CommunicationGroup,
    embedding: Tensor,
    first_norm: Tensor,
    layers: Vec<Layer>,
    lm_head: Tensor,
}

struct Layer {
    attention: AttentionBlock,
    attention_boundary: SublayerBoundary,
    ffn: Ffn,
    ffn_boundary: SublayerBoundary,
}

enum Ffn {
    Dense { mlp: MlpBlock, scales_output: bool },
    Moe(MoeBlock),
}

/// bf16 SwiGLU MLP: the dense FFN and the sink experts.
struct MlpBlock {
    name_prefix: &'static str,
    gate_up: Tensor,
    down: Tensor,
    intermediate: Dim,
}

impl MlpBlock {
    fn new(layer: u32, name_prefix: &'static str, hidden: &Dim, intermediate: Dim) -> Self {
        let weight = |name: &str, output: Dim, input: Dim| dsl::parameter(&format!("layers.{layer}.{name_prefix}.{name}.weight"), vec![output, input], ACTIVATION);
        MlpBlock {
            name_prefix,
            gate_up: weight("gate_up", 2 * intermediate.clone(), hidden.clone()),
            down: weight("down", hidden.clone(), intermediate.clone()),
            intermediate,
        }
    }

    fn forward(&self, hidden: Tensor) -> Tensor {
        let name_prefix = self.name_prefix;
        let gate_up = op::gemm(&format!("{name_prefix}.gate_up"), hidden, self.gate_up.transposed(), GemmOutput::New);
        let activated = op::clamped_swiglu_by_bytes(&format!("{name_prefix}.act_and_mul"), gate_up, self.intermediate.clone(), None);
        op::gemm(&format!("{name_prefix}.down"), activated, self.down.transposed(), GemmOutput::New)
    }
}

struct AttentionBlock {
    qkvr_proj: Tensor,
    o_proj: Tensor,
    conv_state: Tensor,
    heads: VarlenAttentionHeads,
    cache: VarlenKvCache,
    relative: RelativeFeature,
    is_local: bool,
    conv_kernel_size: u32,
}

impl AttentionBlock {
    fn forward(&self, normed: Tensor) -> Tensor {
        let projected = op::gemm("attn.qkvr_proj", normed, self.qkvr_proj.transposed(), GemmOutput::New);
        // Only the global layers scale the query by the context length.
        let prepared = op::sconv_qkvr_prep("attn.qkvr_prep", projected, self.conv_state, &self.heads, self.relative, !self.is_local, self.conv_kernel_size, self.cache.page_size);
        let attention = op::rel_bias_attention("attn.rel_attention", prepared.query, prepared.relative, &self.heads, &self.cache, self.is_local, self.relative.extent, UNIFORM_DECODE_ROWS);
        op::gemm("attn.o_proj", attention, self.o_proj.transposed(), GemmOutput::New)
    }
}

/// The fused kernel from a sublayer's output to the next sublayer's input.
struct SublayerBoundary {
    conv_state: Tensor,
    /// The next sublayer's norm.
    norm: Tensor,
}

struct MoeBlock {
    router: Tensor,
    score_bias: Option<Tensor>,
    global_scale: Option<Tensor>,
    sinks: MlpBlock,
    precision: InklingExpertPrecision,
    routing: ExpertRouting,
    /// One per EP rank, ordered by load (0 = busiest). Without EP there is one, with intermediate sharded by TP.
    experts: Vec<ExpertWeights>,
}

impl MoeBlock {
    /// Returns (routed partial sum, sink partial sum); the wall time is the busiest EP rank's.
    fn forward(&self, model: &InklingModelCfg, normed: Tensor) -> (Tensor, Tensor) {
        let router_logits = op::gemm_fp32_output("moe.router", normed, self.router);
        let (weights, expert_ids) = op::moe_sink_gate_select("moe.gate_select", router_logits, model.n_routed_experts, model.n_shared_experts, model.num_experts_per_tok, self.score_bias, self.global_scale);
        // The select kernel writes strided slices, which are copied to contiguous ones; a single row is already contiguous: no launch.
        let selected = dsl::when(&BatchPredicate::row_count_at_most(RowCountSource::PaddedTokens, 1).negated(), || {
            [("moe.topk_weights_copy", weights), ("moe.topk_ids_copy", expert_ids)].map(|(name, tensor)| op::elementwise(name, &[tensor], vec![tensor.last_dim()], tensor.dtype()))
        });
        let overlapped = BatchPredicate::flag(SINKS_ON_AUX_STREAM);
        dsl::own_rank("moe.ranks", dsl::per_rank(self.experts.len() as u32, |rank| {
            let (concurrent_sinks, concurrent_routed) = dsl::when(&overlapped, || {
                let (sinks_done, sinks) = dsl::start_async(SINK_STREAM, || self.sinks.forward(normed));
                let routed = self.routed_experts(rank, normed, selected[1]);
                dsl::wait(sinks_done);
                (sinks, routed)
            });
            let (serial_routed, serial_sinks) = dsl::when(&overlapped.negated(), || (self.routed_experts(rank, normed, selected[1]), self.sinks.forward(normed)));
            (dsl::select(&overlapped, concurrent_routed, serial_routed, &format!("moe.rank{rank}.routed")), dsl::select(&overlapped, concurrent_sinks, serial_sinks, &format!("moe.rank{rank}.sinks")))
        }))
    }

    fn routed_experts(&self, rank: u32, normed: Tensor, expert_ids: Tensor) -> Tensor {
        let weights = self.experts[rank as usize];
        let name = format!("moe.routed_rank{rank}");
        match self.precision {
            InklingExpertPrecision::Nvfp4 => {
                let quantized = op::nvfp4_quant(&format!("{name}.input_quant"), normed, NVFP4_GROUP, "linear_e4m3");
                op::fused_moe(&format!("{name}.fused_moe"), normed, quantized, NVFP4_GROUP, expert_ids, weights, &self.routing, rank)
            }
            InklingExpertPrecision::Bf16 => op::bf16_fused_moe(&format!("{name}.fused_moe"), normed, expert_ids, weights, &self.routing, rank),
        }
    }
}

impl<'a> Inkling<'a> {
    fn new(model: &'a InklingModelCfg, parallel: &InklingVllmParallel, demand: &InklingExpertDemand) -> Self {
        let tp = Dim::param("tp", u32::from(parallel.tp_size));
        let hidden = Dim::param("hidden", model.hidden);
        let per_rank = |what: &str, value: u32| {
            assert!(value % tp.get() == 0, "{what} {value} 不能被 tp {} 整除", tp.get());
            Dim::from(value) / tp.clone()
        };
        let norm = |name: String| dsl::parameter(&name, vec![hidden.clone()], ACTIVATION);
        // The short convolution sees only the last kernel_size tokens; the history is stored per request.
        let conv_state = |name: String, width: Dim| dsl::request_state(&name, vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(width), Extent::Fixed(model.sconv_kernel_size.into())], ACTIVATION);
        let attention = |layer: u32| {
            let is_local = model.is_local(layer);
            let (query_heads, kv_heads, head_dim, extent) = if is_local {
                (model.swa_num_attention_heads, model.swa_num_key_value_heads, model.swa_head_dim, model.sliding_window_size)
            } else {
                (model.num_attention_heads, model.num_key_value_heads, model.head_dim, model.rel_extent)
            };
            let heads = VarlenAttentionHeads { query_heads: per_rank("query 头数", query_heads), kv_heads: per_rank("KV 头数", kv_heads), head_dim: head_dim.into(), value_head_dim: head_dim.into() };
            let query_width = heads.query_heads.clone() * heads.head_dim.clone();
            let qkvr_width = query_width.clone() + 2 * heads.kv_heads.clone() * heads.head_dim.clone() + heads.query_heads.clone() * model.d_rel;
            AttentionBlock {
                conv_state: conv_state(format!("layers.{layer}.attn.conv_state"), qkvr_width.clone()),
                qkvr_proj: dsl::parameter(&format!("layers.{layer}.attn.qkvr_proj.weight"), vec![qkvr_width, hidden.clone()], ACTIVATION),
                o_proj: dsl::parameter(&format!("layers.{layer}.attn.o_proj.weight"), vec![hidden.clone(), query_width], ACTIVATION),
                heads,
                cache: VarlenKvCache { dtype: ACTIVATION, page_size: PAGE_SIZE, layout: "lbnhc".to_string(), max_model_len: parallel.max_model_len },
                relative: RelativeFeature { width: model.d_rel, extent },
                is_local,
                conv_kernel_size: model.sconv_kernel_size,
            }
        };
        let moe = |layer: u32, precision: InklingExpertPrecision| {
            let (dtype, demand) = match precision {
                InklingExpertPrecision::Nvfp4 => (DType::Nvfp4E2m1, &demand.nvfp4),
                InklingExpertPrecision::Bf16 => (ACTIVATION, &demand.bf16),
            };
            let (rank_count, local_experts, intermediate) = if parallel.enable_expert_parallel {
                (tp.get(), per_rank("n_routed_experts", model.n_routed_experts), Dim::from(model.intermediate_size))
            } else {
                (1, Dim::from(model.n_routed_experts), per_rank("intermediate_size", model.intermediate_size))
            };
            let expert_weight = |rank: u32, name: &str, rows: Dim, columns: Dim| dsl::parameter(&format!("layers.{layer}.moe.routed_rank{rank}.{name}.weight"), vec![local_experts.clone(), rows, columns], dtype);
            MoeBlock {
                router: dsl::parameter(&format!("layers.{layer}.moe.router.weight"), vec![model.router_logits_width().into(), hidden.clone()], ACTIVATION),
                score_bias: model.use_gate_bias.then(|| dsl::parameter(&format!("layers.{layer}.moe.gate_bias"), vec![model.n_routed_experts.into()], DType::Fp32)),
                global_scale: model.use_global_scale.then(|| dsl::parameter(&format!("layers.{layer}.moe.global_scale"), vec![1.into()], DType::Fp32)),
                sinks: MlpBlock::new(layer, "moe.sinks", &hidden, per_rank("sink 专家宽度", model.intermediate_size * model.n_shared_experts)),
                precision,
                routing: ExpertRouting {
                    num_experts: model.n_routed_experts.into(),
                    top_k: model.num_experts_per_tok,
                    n_group: 1,
                    topk_group: 1,
                    scaling_numerator: model.route_scale.0,
                    scaling_denominator: model.route_scale.1,
                    method: "minimax2".to_string(),
                    demand: demand.clone().unwrap_or_else(|| panic!("没有给 {precision:?} MoE 层的专家负载")),
                    gated_activation: None,
                    extra_token_points: Vec::new(),
                    rule: RoutingRule::default(),
                    swiglu_limit: None,
                },
                experts: (0..rank_count).map(|rank| ExpertWeights {
                    gate_up: expert_weight(rank, "gate_up", 2 * intermediate.clone(), hidden.clone()),
                    down: expert_weight(rank, "down", hidden.clone(), intermediate.clone()),
                    score_bias: None,
                }).collect(),
            }
        };
        let boundary = |layer: u32, sublayer: &str| SublayerBoundary {
            conv_state: conv_state(format!("layers.{layer}.{sublayer}.output_conv_state"), hidden.clone()),
            norm: norm(format!("layers.{layer}.{sublayer}.next_norm.weight")),
        };
        Inkling {
            model,
            hidden: hidden.clone(),
            tensor_parallel: CommunicationGroup { rank_count: tp.get(), fabric: Fabric::Nvlink },
            embedding: dsl::parameter("embedding.weight", vec![model.vocab_size.into(), hidden.clone()], ACTIVATION),
            first_norm: norm("layers.0.input_norm.weight".to_string()),
            layers: (0..model.num_layers).map(|layer| Layer {
                attention: attention(layer),
                attention_boundary: boundary(layer, "attn"),
                ffn: match model.expert_precision(layer) {
                    None => Ffn::Dense {
                        mlp: MlpBlock::new(layer, "ffn", &hidden, per_rank("dense_intermediate_size", model.dense_intermediate_size)),
                        scales_output: model.use_global_scale,
                    },
                    Some(precision) => Ffn::Moe(moe(layer, precision)),
                },
                ffn_boundary: boundary(layer, "ffn"),
            }).collect(),
            lm_head: dsl::parameter("lm_head.weight", vec![per_rank("vocab_size", model.vocab_size), hidden], ACTIVATION),
        }
    }

    fn cross_boundary(&self, name: &str, boundary: &SublayerBoundary, partial: Tensor, shared: Option<Tensor>, residual: Tensor) -> (Tensor, Tensor) {
        op::rs_sconv_ag_residual_rms_norm(name, partial, shared, residual, boundary.conv_state, boundary.norm, self.model.sconv_kernel_size, self.tensor_parallel)
    }

    fn layer(&self, layer: &Layer, residual: Tensor, normed: Tensor) -> (Tensor, Tensor) {
        let attended = layer.attention.forward(normed);
        let (residual, normed) = self.cross_boundary("attn.rs_sconv_ag_norm", &layer.attention_boundary, attended, None, residual);
        let (partial, shared) = match &layer.ffn {
            Ffn::Dense { mlp, scales_output } => {
                let output = mlp.forward(normed);
                (if *scales_output { op::elementwise("ffn.global_scale", &[output], vec![self.hidden.clone()], ACTIVATION) } else { output }, None)
            }
            Ffn::Moe(moe) => {
                let (routed, sinks) = moe.forward(self.model, normed);
                (routed, Some(sinks))
            }
        };
        self.cross_boundary("ffn.rs_sconv_ag_norm", &layer.ffn_boundary, partial, shared, residual)
    }

    #[program("forward")]
    fn forward(&self) {
        let hidden_bytes = self.hidden.clone() * ACTIVATION.size_bytes();
        // The token id and its valid flag are 4 bytes each, not priced. One launch writes the residual stream and the normed activation.
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::PaddedTokens)], DType::Fp32, false);
        let embedded = op::elementwise_with_bytes("embed", &[token_ids, self.embedding, self.first_norm], RowCountSource::PaddedTokens, hidden_bytes.clone() + 8, 2 * hidden_bytes, 2 * self.hidden.clone(), ACTIVATION);
        dsl::define_parts(embedded, &[("residual", self.hidden.clone()), ("normed", self.hidden.clone())]);
        if self.layers.iter().any(|layer| !layer.attention.is_local) {
            // One factor per token, computed from the position (4 bytes) by a chain of small eager kernels.
            let mut tau = token_ids;
            for launch in 0..LOG_SCALING_TAU_LAUNCHES {
                tau = op::elementwise_with_bytes(&log_scaling_call(launch), &[tau], RowCountSource::PaddedTokens, 4.into(), 4.into(), 1.into(), DType::Fp32);
            }
        }
        let (mut residual, mut normed) = (dsl::part(embedded, "residual"), dsl::part(embedded, "normed"));
        for (index, layer) in self.layers.iter().enumerate() {
            (residual, normed) = dsl::in_layer(index, || self.layer(layer, residual, normed));
        }
        dsl::omitted_launch("select_last_tokens", &[normed], "the engine copies each request's last row before lm_head; the copy is not recorded");
        let last_tokens = dsl::view_with_rows(normed, RowCountSource::Requests, "last_tokens");
        let logits = op::gemm("lm_head", last_tokens, self.lm_head.transposed(), GemmOutput::New);
        dsl::output_port("logits", vec![op::all_gather_as_all_reduce("logits_all_gather", logits, self.tensor_parallel)]);
    }

    /// Default candidate backends of every kernel.
    fn backend_defaults(&self) -> BackendDefaults {
        let mut defaults = BackendDefaults::new()
            .kind::<ElementwiseSpec>(&["triton"])
            .kind::<SingleGemmSpec>(&["torch_linear_vllm"])
            .kind::<SconvQkvrPrepSpec>(&["vllm_triton"])
            .kind::<RelBiasAttentionSpec>(&["tml_fa4"])
            .kind::<RsSconvAgResidualRmsNormSpec>(&["vllm_lamport_triton"])
            .kind::<GemmFp32OutputSpec>(&["vllm_ll_bf16_auto"])
            .kind::<MoeSinkGateSelectSpec>(&["vllm_triton"])
            .kind::<Nvfp4QuantSpec>(&["vllm_cuda"])
            .kind::<Nvfp4FusedMoeSpec>(&["flashinfer_trtllm_routed_sm100_fork"])
            .kind::<Bf16FusedMoeSpec>(&["flashinfer_trtllm_sm100"])
            .kind::<AllReduceSpec>(&["nccl"]);
        // Small eager torch kernels; a call does not exist when the model lacks that part.
        let mut torch_calls: Vec<String> = Vec::new();
        if self.layers.iter().any(|layer| !layer.attention.is_local) {
            torch_calls.extend((0..LOG_SCALING_TAU_LAUNCHES).map(log_scaling_call));
        }
        if self.layers.iter().any(|layer| matches!(layer.ffn, Ffn::Moe(_))) {
            torch_calls.extend(["moe.topk_weights_copy", "moe.topk_ids_copy"].map(String::from));
        }
        if self.layers.iter().any(|layer| matches!(layer.ffn, Ffn::Dense { scales_output: true, .. })) {
            torch_calls.push("ffn.global_scale".to_string());
        }
        for call in &torch_calls {
            defaults = defaults.call(call, &["torch"]);
        }
        defaults
    }
}

fn log_scaling_call(launch: u32) -> String {
    format!("log_scaling_tau.{launch}")
}

/// The sink experts use the aux stream when the padded rows are within vLLM's threshold and the kernels can really run in parallel: a
/// pure decode that replays the full graph, or eager execution without a graph.
fn sinks_on_aux_stream(batch: &IterationBatch, capture_sizes: &[u32]) -> bool {
    batch.padded_token_count <= SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD && (is_uniform_decode(batch) || !fits_capture(capture_sizes, batch.token_count))
}

pub fn build(model_name: String, model: &InklingModelCfg, parallel: &InklingVllmParallel, demand: &InklingExpertDemand, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
    assert!(parallel.tp_size >= 2, "子层边界的融合 kernel 至少要 2 个 rank");
    let mut backends = BackendDefaults::new();
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(&[UNIFORM_DECODE_ROWS]);
        let network = Inkling::new(model, parallel, demand);
        network.forward();
        backends = network.backend_defaults();
    });
    let forward = CompiledProgram::build(&recording, "forward", &model_name, LayerFolding::AllIdentical, &backends, bridge)?;
    let (capture_sizes, max_model_len) = (sorted_capture_sizes(&parallel.cudagraph_capture_sizes), parallel.max_model_len);
    Ok(UnisonIterwiseModel {
        name: model_name,
        forward,
        batch_rule: Box::new(move |input| {
            let batch = with_uniform_decode_rows(single_group(input, max_model_len)?.with_graph_padding(&capture_sizes));
            let overlapped = sinks_on_aux_stream(&batch, &capture_sizes);
            Ok(batch.with_flag(SINKS_ON_AUX_STREAM, overlapped))
        }),
        kv_cache_layout: kv_cache_layout(model, parallel.tp_size),
        weight_layout: None,
        gpus_per_replica: parallel.tp_size,
        attention_dp_groups: 1,
        logs_decode_kv_lens: true,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use serde_json::{json, Value};

    use super::*;
    use crate::contract::ArchGroupInput;
    use crate::arch::inkling_vllm_nvfp4_rel_attn_moe as original;
    use crate::timing::expert_demand::ExpertDemand;
    use crate::timing::routing::RoutingDistribution;
    use crate::unison::model::arch_comparison::{call_configs, config_file, contexts, group, hub_file, iteration, missing_profile_rows, ComparedDeployment};
    use crate::unison::model::golden::Golden;

    const MAX_MODEL_LEN: u32 = 131_072;

    fn model(config: &str) -> InklingModelCfg {
        InklingModelCfg::from_json(&config_file(config)).unwrap()
    }

    fn compare(name: &str, model: &InklingModelCfg, parallel: &InklingVllmParallel, demand: &InklingExpertDemand, bridge: &PerfApiBridge) -> ComparedDeployment {
        let configs = original::build_configs(model, parallel, demand).unwrap();
        let before = original::build("inkling".into(), original::resolve_configs(&configs), bridge).unwrap();
        let tree = before.cost_tree();
        ComparedDeployment::new(name, before, tree, build("inkling".into(), model, parallel, demand, bridge).unwrap())
    }

    fn uniform() -> InklingExpertDemand {
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(256), 7);
        InklingExpertDemand { nvfp4: Some(demand.clone()), bf16: Some(demand) }
    }

    fn parallel(tp_size: u16, enable_expert_parallel: bool, cudagraph_capture_sizes: Vec<u32>) -> InklingVllmParallel {
        InklingVllmParallel { tp_size, enable_expert_parallel, max_model_len: MAX_MODEL_LEN, gpu_name: "NVIDIA B200".into(), cudagraph_capture_sizes }
    }

    fn capture_sizes() -> Vec<u32> {
        [1, 2, 4].into_iter().chain((8..=256).step_by(8)).chain((272..=2048).step_by(16)).collect()
    }

    const PUBLIC_DEPLOYMENTS: [(&str, u16, &str); 2] = [
        ("inkling_small_nvfp4.json", 4, "inkling_small_nvfp4/vllm/diverse_100/capture/20261008/manifest.json"),
        ("inkling_nvfp4.json", 8, "inkling_nvfp4/vllm/diverse_100/capture/20261009/manifest.json"),
    ];

    /// The public preset (measured routing from the corpus); the full-graph capture sizes are an argument.
    fn public(index: usize, cudagraph_capture_sizes: Vec<u32>, bridge: &PerfApiBridge) -> ComparedDeployment {
        let (config, tp_size, corpus) = PUBLIC_DEPLOYMENTS[index];
        let (model, corpus) = (model(config), hub_file(&format!("a6959f415133a183260ecba335fbdb0fb12c3db8/{corpus}")));
        let demand = |precision| model.moe_layer_range(precision).unwrap().map(|layers| ExpertDemand::corpus(&corpus, 1, layers).unwrap());
        let demand = InklingExpertDemand { nvfp4: demand(InklingExpertPrecision::Nvfp4), bf16: demand(InklingExpertPrecision::Bf16) };
        compare(&format!("公开 {config} tp{tp_size} corpus 捕获 {} 种", cudagraph_capture_sizes.len()), &model, &parallel(tp_size, true, cudagraph_capture_sizes), &demand, bridge)
    }

    fn batches() -> Vec<(&'static str, Vec<ArchGroupInput>)> {
        vec![
            ("decode 补齐 37→40", vec![group(&[], &contexts(37, 900))]),
            ("decode 256（aux stream 上限）", vec![group(&[], &contexts(256, 300))]),
            ("decode 257→272（aux stream 上限外）", vec![group(&[], &contexts(257, 300))]),
            ("单 token", vec![group(&[], &[7])]),
            ("prefill", vec![group(&[(0, 1500), (8192, 548)], &[])]),
            ("混合", vec![group(&[(4096, 700), (0, 90)], &contexts(24, 1000))]),
            ("混合，行数在 aux stream 上限内", vec![group(&[(4096, 100)], &contexts(24, 1000))]),
            ("只追加 1 个 token 的 prefill", vec![group(&[(6000, 1), (900, 1)], &contexts(9, 2000))]),
            ("短 append", vec![group(&[(6000, 1), (9000, 3)], &contexts(9, 2000))]),
            ("超过最大捕获 2049", vec![group(&[(0, 2040)], &contexts(9, 2000))]),
        ]
    }

    fn build_small_tp4(cudagraph_capture_sizes: Vec<u32>) -> UnisonIterwiseModel {
        let parallel = parallel(4, true, cudagraph_capture_sizes);
        build("inkling".into(), &model("inkling_small_nvfp4.json"), &parallel, &uniform(), &PerfApiBridge::structure_only()).unwrap()
    }

    /// Shapes of the Inkling-Small capture at TP4 (`PUBLIC_DEPLOYMENTS`).
    #[test]
    fn tp4_shapes_match_the_capture() {
        let model = build_small_tp4(capture_sizes());
        let shapes = |call: &str, fields: &[&str]| call_configs(model.forward.tree(), call, fields);
        // Dense FFN: 16384 / 4 = 4096 per rank, gate and up in one product; then the global scale over one bf16 hidden row.
        assert_eq!(shapes("ffn.gate_up", &["n", "k", "dtype"]), json!([[8192, 4096, "bf16"]]));
        assert_eq!(shapes("ffn.down", &["n", "k", "dtype"]), json!([[4096, 4096, "bf16"]]));
        assert_eq!(shapes("ffn.global_scale", &["input_bytes_per_token"]), json!([[8192]]));
        // Two sinks x 2048 / 4 = 1024 per rank.
        assert_eq!(shapes("moe.sinks.gate_up", &["n", "k"]), json!([[2048, 4096]]));
        assert_eq!(shapes("moe.sinks.down", &["n", "k"]), json!([[4096, 1024]]));
        assert_eq!(shapes("lm_head", &["n", "k"]), json!([[50256, 4096]]));
        // q 1024 | k 256 | v 256 | r 128.
        assert_eq!(shapes("attn.qkvr_proj", &["n", "k"]), json!([[1664, 4096]]));
        assert_eq!(shapes("attn.o_proj", &["n", "k"]), json!([[4096, 1024]]));
        // Only the global layers, with the longer relative extent, scale by the log of the context.
        let sorted = |rows: Value| rows.as_array().unwrap().iter().map(Value::to_string).collect::<BTreeSet<_>>();
        assert_eq!(sorted(shapes("attn.qkvr_prep", &["rel_extent", "apply_log_scaling"])), sorted(json!([[512, false], [1024, true]])));
        assert_eq!(sorted(shapes("attn.rel_attention", &["rel_extent", "is_local"])), sorted(json!([[512, true], [1024, false]])));
        // The sinks' output joins the reduce after an MoE block, not the one after attention.
        assert_eq!(shapes("attn.rs_sconv_ag_norm", &["has_shared"]), json!([[false]]));
        assert_eq!(sorted(shapes("ffn.rs_sconv_ag_norm", &["has_shared"])), sorted(json!([[false], [true]])));
        // Every rank runs the routed experts of both precisions, 256 / 4 of them.
        for rank in 0..4 {
            let call = format!("inkling.moe.routed_rank{rank}.fused_moe");
            let kinds: BTreeSet<_> = model.forward.tree().slots.iter().filter(|slot| slot.name == call).map(|slot| slot.kind.as_str()).collect();
            assert_eq!(kinds, BTreeSet::from(["bf16_fused_moe", "nvfp4_fused_moe"]));
            assert_eq!(shapes(&call, &["num_local_experts"]), json!([[64]]));
        }
    }

    #[test]
    fn sinks_overlap_on_full_graph_decode_or_eager_steps_up_to_the_threshold() {
        let overlaps = |sizes: Vec<u32>, group: ArchGroupInput| (build_small_tp4(sizes).batch_rule)(&iteration(1, &[group])).unwrap().flag(SINKS_ON_AUX_STREAM);
        // Pure decode replays a FULL graph: sinks on the aux stream.
        assert!(overlaps(capture_sizes(), group(&[], &[300; 28])));
        assert!(overlaps(capture_sizes(), group(&[], &[2086])));
        // A prefill chunk replays a breakable piecewise graph, captured with the sinks inline, even at T <= 256 (the capture: T 56..152).
        assert!(!overlaps(capture_sizes(), group(&[(0, 50)], &[400; 7])));
        assert!(!overlaps(capture_sizes(), group(&[(0, 128)], &[])));
        // Above the threshold (256 rows) the fork never passes the aux stream.
        assert!(!overlaps(capture_sizes(), group(&[], &[400; 300])));
        assert!(!overlaps(capture_sizes(), group(&[(0, 2020)], &[400; 8])));
        // A step above the largest captured size runs eagerly: the aux stream is back while it stays within the threshold.
        assert!(overlaps(vec![1, 2, 4, 8, 16, 32], group(&[(0, 40)], &[])));
    }

    #[test]
    fn full_graph_decode_launches_attention_over_the_capture_size() {
        // The FULL graph pads seq_lens to the capture size, and FlashAttention-4 takes its split count from it.
        let model = build_small_tp4(vec![1, 2, 4, 8, 16, 24, 32]);
        let rows = |group: ArchGroupInput| (model.batch_rule)(&iteration(1, &[group])).unwrap().resolve_row_count(UNIFORM_DECODE_ROWS);
        assert_eq!([9, 8, 3].map(|decodes| rows(group(&[], &vec![400; decodes]))), [16, 8, 4]);
        // A prefill chunk runs piecewise over the real requests.
        assert_eq!(rows(group(&[(0, 50)], &[400; 7])), 0);
        // Past the largest captured size the step runs eagerly, unpadded.
        assert_eq!(rows(group(&[], &[400; 33])), 33);
    }

    #[test]
    fn kernels_and_layouts_match_original_arch() {
        let mut golden = Golden::open("inkling/kernels_and_layouts_match_original_arch");
        let bridge = PerfApiBridge::structure_only();
        for config in ["inkling_small_nvfp4.json", "inkling_nvfp4.json"] {
            let model = model(config);
            for tp_size in [2, 4, 8] {
                for enable_expert_parallel in [true, false] {
                    for sizes in [capture_sizes(), Vec::new()] {
                        let name = format!("{config} tp{tp_size} ep={enable_expert_parallel} 捕获 {} 种", sizes.len());
                        compare(&name, &model, &parallel(tp_size, enable_expert_parallel, sizes), &uniform(), &bridge).assert_same_structure(&mut golden);
                    }
                }
            }
        }
        golden.finish();
    }

    #[test]
    fn rejects_the_inputs_the_original_rejects() {
        let mut golden = Golden::open("inkling/rejects_the_inputs_the_original_rejects");
        let deployment = compare("tp4", &model("inkling_small_nvfp4.json"), &parallel(4, true, capture_sizes()), &uniform(), &PerfApiBridge::structure_only());
        deployment.assert_same_rejections(&mut golden, MAX_MODEL_LEN);
        golden.finish();
    }

    #[test]
    #[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的语料"]
    fn inkling_metrics_match_original_arch() {
        let mut golden = Golden::open("inkling/inkling_metrics_match_original_arch");
        let bridge = PerfApiBridge::new().unwrap();
        (0..PUBLIC_DEPLOYMENTS.len()).for_each(|index| public(index, capture_sizes(), &bridge).assert_same_metrics(&mut golden, &batches()));
        golden.finish();
    }

    /// Without any captured full graph (all eager), another set of conditions holds.
    #[test]
    #[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的语料"]
    fn inkling_eager_metrics_match_original_arch() {
        let mut golden = Golden::open("inkling/inkling_eager_metrics_match_original_arch");
        public(0, Vec::new(), &PerfApiBridge::new().unwrap()).assert_same_metrics(&mut golden, &batches());
        golden.finish();
    }

    #[test]
    #[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的语料"]
    fn inkling_missing_profile_rows() {
        for index in 0..PUBLIC_DEPLOYMENTS.len() {
            println!("{} 缺行：{:?}", PUBLIC_DEPLOYMENTS[index].0, missing_profile_rows(|bridge| drop(public(index, capture_sizes(), bridge))));
        }
    }

    #[test]
    #[ignore = "计时，用 --release"]
    fn inkling_eval_time() {
        let bridge = PerfApiBridge::new().unwrap();
        (0..PUBLIC_DEPLOYMENTS.len()).for_each(|index| public(index, capture_sizes(), &bridge).print_eval_time(&[&batches()[0], &batches()[5]]));
    }
}
