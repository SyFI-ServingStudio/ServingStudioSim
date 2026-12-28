//! MiMo-V2 在 vLLM 上的 fp8 部署（TP = EP）：全局层和滑窗层交替，FFN 是 dense MLP 或只有 routed experts 的 MoE。
//! 对照 `arch/mimo_v2_vllm_fp8_swa_moe.rs`。
//!
//! 每个子层的输出在 TP 组内求和、加残差、过下一个子层的 norm：行数在融合 kernel 上限内时是一次发射，否则拆开。
//! embedding 后面也有一次这样的边界（每个 rank 只有自己那份词表的结果）。

pub mod config;

use crate::unison::model::mimo_v2::config::{MimoV2AttnShape, MimoV2ModelCfg};
use crate::unison::model::mimo_v2::config::{MimoV2VllmParallel, kv_cache_layout, kv_heads_per_rank, kv_page_sizes};
use crate::common::Fabric;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::all_reduce_fusion::fused_all_reduce_refusal;
use crate::timing::kernels::{
    AllReduceResidualRmsNormSpec, AllReduceSpec, ElementwiseSpec, Fa4VarlenAttentionSpec, Fp8PerTokenGroupQuantSpec, GemmFp32OutputSpec, KvCacheAppendSpec,
    Nvfp4FusedMoeSpec, SingleGemmSpec,
};
use crate::timing::{BackendDefaults, BuildError, Dim, PerfApiBridge};
use crate::unison::batch::RowCountSource;
use crate::unison::compile::{CompiledProgram, LayerFolding};
use crate::unison::dsl::{self, program, Extent, Tensor};
use crate::unison::model::iterwise::{single_group, sorted_capture_sizes, with_uniform_decode_rows, UnisonIterwiseModel, UNIFORM_DECODE_ROWS};
use crate::unison::op::math::{BlockScaleLayout, RoutingRule};
use crate::unison::op::{self, AllReduceNormNames, CommunicationGroup, ExpertRouting, ExpertWeights, GemmOutput, PagedKvCache, VarlenAttentionHeads, VarlenKvCache};

const ACTIVATION: DType = DType::Bf16;
const FUSED_ALL_REDUCE_NORM_BACKENDS: &[&str] = &["flashinfer_mnnvl"];

/// 每个 kernel 的默认候选 backend，与原 arch 的常量相同。
fn backend_defaults() -> BackendDefaults {
    BackendDefaults::new()
        .kind::<ElementwiseSpec>(&["triton"])
        .kind::<Fp8PerTokenGroupQuantSpec>(&["vllm_cuda"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Fp8E4m3, &["deepgemm"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear_vllm"])
        .kind::<GemmFp32OutputSpec>(&["torch_cublas"])
        .kind::<KvCacheAppendSpec>(&["vllm_triton_diffkv"])
        .kind::<Fa4VarlenAttentionSpec>(&["vllm_fa4"])
        .kind::<Nvfp4FusedMoeSpec>(&["flashinfer_trtllm_sm100_mxfp4_bf16"])
        .kind::<AllReduceResidualRmsNormSpec>(FUSED_ALL_REDUCE_NORM_BACKENDS)
        .kind::<AllReduceSpec>(&["nccl"])
}

struct MimoV2<'a> {
    model: &'a MimoV2ModelCfg,
    hidden: Dim,
    tensor_parallel: CommunicationGroup,
    /// 这个 GPU 和 TP 数有没有融合的 all-reduce + norm。
    fuses_all_reduce_norm: bool,
    routing: ExpertRouting,
    embedding: Tensor,
    layers: Vec<Layer>,
    final_norm: Tensor,
    lm_head: Tensor,
}

struct Layer {
    input_norm: Tensor,
    attention: AttentionBlock,
    post_attention_norm: Tensor,
    ffn: Ffn,
}

enum Ffn {
    Dense(MlpBlock),
    Moe { router: Tensor, experts: Vec<ExpertWeights> },
}

/// Dense FFN with 128x128 block FP8 weights; each gemm's input is quantized first.
struct MlpBlock {
    gate_up: Tensor,
    down: Tensor,
    intermediate: Dim,
}

impl MlpBlock {
    fn new(layer: u32, hidden: &Dim, intermediate: Dim) -> Self {
        let weight = |name: &str, output: Dim, input: Dim| dsl::parameter(&format!("layers.{layer}.ffn.{name}.weight"), vec![output, input], DType::Fp8E4m3);
        MlpBlock {
            gate_up: weight("gate_up", 2 * intermediate.clone(), hidden.clone()),
            down: weight("down", hidden.clone(), intermediate.clone()),
            intermediate,
        }
    }

    fn forward(&self, hidden: Tensor) -> Tensor {
        let quantize = |name: &str, input: Tensor| op::fp8_quant_with_scale_layout(name, input, 128, "ue8m0_packed_int32", BlockScaleLayout::PackedUe8m0);
        let gate_up = op::gemm("ffn.gate_up", quantize("ffn.gate_up_input_quant", hidden), self.gate_up.transposed(), GemmOutput::New);
        let activated = op::clamped_swiglu_by_bytes("ffn.act_and_mul", gate_up, self.intermediate.clone(), None);
        op::gemm("ffn.down", quantize("ffn.down_input_quant", activated), self.down.transposed(), GemmOutput::New)
    }
}

/// 一个 rank 的 attention：QKV 是 fp8 linear，rope 只转每个头的前 rotary_dim 维，value 的头宽和 query/key 不同。
struct AttentionBlock {
    qkv_proj: Tensor,
    o_proj: Tensor,
    heads: VarlenAttentionHeads,
    cache: VarlenKvCache,
    window: u32,
    sinks: bool,
    replays_graph: bool,
    quant_group_size: u32,
    rotary_dim: u32,
}

impl AttentionBlock {
    fn forward(&self, normed: Tensor) -> Tensor {
        let VarlenAttentionHeads { query_heads, kv_heads, head_dim, value_head_dim } = &self.heads;
        let quantized = op::fp8_per_token_group_quant("attn.qkv_proj.input_quant", normed, self.quant_group_size, "ue8m0_packed_int32");
        let qkv = op::gemm("attn.qkv_proj.gemm", quantized, self.qkv_proj.transposed(), GemmOutput::New);
        // rope 读 QKV、每 token 的位置（8 字节）和一行 cos/sin。
        let qkv_bytes = qkv.last_dim() * ACTIVATION.size_bytes();
        let rope_input_bytes = qkv_bytes.clone() + 8 + self.rotary_dim * ACTIVATION.size_bytes();
        let rotated = op::elementwise_with_bytes("attn.rope", &[qkv], RowCountSource::PaddedTokens, rope_input_bytes, qkv_bytes, qkv.last_dim(), ACTIVATION);
        dsl::define_parts(rotated, &[("query", query_heads.clone() * head_dim.clone()), ("key", kv_heads.clone() * head_dim.clone()), ("value", kv_heads.clone() * value_head_dim.clone())]);
        op::kv_cache_append("attn.kv_append", dsl::part(rotated, "key"), dsl::part(rotated, "value"), &self.heads,
            &PagedKvCache { dtype: self.cache.dtype, block_size: self.cache.page_size, layout: "NHD".to_string(), scale_granularity: "tensor".to_string() });
        let attention = op::varlen_attention("attn.attention", dsl::part(rotated, "query"), &self.heads, &self.cache, self.window, self.sinks, self.replays_graph, UNIFORM_DECODE_ROWS);
        op::gemm("attn.o_proj", attention, self.o_proj.transposed(), GemmOutput::New)
    }
}

impl<'a> MimoV2<'a> {
    fn new(model: &'a MimoV2ModelCfg, parallel: &MimoV2VllmParallel, demand: &ExpertDemand) -> Result<Self, BuildError> {
        let tp = Dim::param("tp", u32::from(parallel.tp_size));
        let hidden = Dim::param("hidden", model.hidden);
        let per_rank = |what: &str, value: u32| {
            assert!(value % tp.get() == 0, "{what} {value} 不能被 tp {} 整除", tp.get());
            Dim::from(value) / tp.clone()
        };
        let (global_page_size, window_page_size) = kv_page_sizes(model, tp.get())?;
        let norm = |name: String| dsl::parameter(&name, vec![hidden.clone()], ACTIVATION);
        let attention = |layer: u32| -> Result<AttentionBlock, BuildError> {
            let (shape, window, page_size): (&MimoV2AttnShape, u32, u32) = if model.is_swa(layer) { (&model.swa_attn, model.sliding_window_size, window_page_size) } else { (&model.global_attn, 0, global_page_size) };
            let heads = VarlenAttentionHeads {
                query_heads: per_rank("query 头数", shape.num_attention_heads),
                kv_heads: kv_heads_per_rank(shape, tp.get())?.into(),
                head_dim: shape.head_dim.into(),
                value_head_dim: shape.v_head_dim.into(),
            };
            let qkv_width = (heads.query_heads.clone() + heads.kv_heads.clone()) * heads.head_dim.clone() + heads.kv_heads.clone() * heads.value_head_dim.clone();
            Ok(AttentionBlock {
                qkv_proj: dsl::parameter(&format!("layers.{layer}.attn.qkv_proj.weight"), vec![qkv_width, hidden.clone()], DType::Fp8E4m3),
                o_proj: dsl::parameter(&format!("layers.{layer}.attn.o_proj.weight"), vec![hidden.clone(), heads.query_heads.clone() * heads.value_head_dim.clone()], ACTIVATION),
                heads,
                cache: VarlenKvCache { dtype: ACTIVATION, page_size, layout: "lbnhc".to_string(), max_model_len: parallel.max_model_len },
                window,
                sinks: shape.sinks,
                replays_graph: !parallel.cudagraph_capture_sizes.is_empty(),
                quant_group_size: model.fp8_block_size,
                rotary_dim: model.rotary_dim,
            })
        };
        let ffn = |layer: u32| {
            if !model.is_moe(layer) {
                return Ffn::Dense(MlpBlock::new(layer, &hidden, per_rank("intermediate_size", model.dense_intermediate_size)));
            }
            let (local_experts, intermediate) = (per_rank("n_routed_experts", model.n_routed_experts), Dim::from(model.moe_intermediate_size));
            let expert_weight = |rank: u32, name: &str, rows: Dim, columns: Dim| {
                dsl::parameter(&format!("layers.{layer}.moe.routed_rank{rank}.{name}.weight"), vec![local_experts.clone(), rows, columns], DType::Mxfp4E2m1)
            };
            Ffn::Moe {
                router: dsl::parameter(&format!("layers.{layer}.moe.router.weight"), vec![model.n_routed_experts.into(), hidden.clone()], ACTIVATION),
                experts: (0..tp.get()).map(|rank| ExpertWeights {
                    gate_up: expert_weight(rank, "gate_up", 2 * intermediate.clone(), hidden.clone()),
                    down: expert_weight(rank, "down", hidden.clone(), intermediate.clone()),
                    score_bias: None,
                }).collect(),
            }
        };
        Ok(MimoV2 {
            model,
            hidden: hidden.clone(),
            tensor_parallel: CommunicationGroup { rank_count: tp.get(), fabric: Fabric::Nvlink },
            fuses_all_reduce_norm: fused_all_reduce_refusal(FUSED_ALL_REDUCE_NORM_BACKENDS, &parallel.gpu_name, tp.get()).is_none(),
            routing: ExpertRouting {
                num_experts: model.n_routed_experts.into(),
                top_k: model.num_experts_per_tok,
                n_group: model.n_group,
                topk_group: model.topk_group,
                scaling_numerator: model.routed_scaling.0,
                scaling_denominator: model.routed_scaling.1,
                method: "deepseek_v3".to_string(),
                demand: demand.clone(),
                gated_activation: None,
                extra_token_points: Vec::new(),
                rule: RoutingRule::default(),
                swiglu_limit: None,
            },
            embedding: dsl::parameter("embedding.weight", vec![per_rank("vocab_size", model.vocab_size), hidden.clone()], ACTIVATION),
            layers: (0..model.num_layers).map(|layer| Ok(Layer {
                input_norm: norm(format!("layers.{layer}.input_norm.weight")),
                attention: attention(layer)?,
                post_attention_norm: norm(format!("layers.{layer}.post_attention_norm.weight")),
                ffn: ffn(layer),
            })).collect::<Result<_, BuildError>>()?,
            final_norm: norm("final_norm.weight".to_string()),
            lm_head: dsl::parameter("lm_head.weight", vec![per_rank("vocab_size", model.vocab_size), hidden], ACTIVATION),
        })
    }

    /// 求和、加残差、过 norm_weight 的 norm。拆开时后两步是一个 Triton kernel：每行读写 separate_norm_tensors 个 hidden
    /// （子层边界是求和结果和残差，embedding 边界没有残差）。返回 (新的残差流, norm 后的激活)。
    fn reduce_and_normalize(&self, boundary: &str, partial: Tensor, residual: Tensor, norm_weight: Tensor, separate_norm_tensors: u32) -> (Tensor, Tensor) {
        let fused = format!("{boundary}.ar_norm.fused");
        let names = AllReduceNormNames { all_reduce: &format!("{boundary}.ar_norm.all_reduce"), fused: self.fuses_all_reduce_norm.then_some(fused.as_str()) };
        op::all_reduce_then_norm(&names, partial, residual, norm_weight, self.tensor_parallel, None, |summed| {
            let row_bytes = self.hidden.clone() * (separate_norm_tensors * ACTIVATION.size_bytes());
            op::elementwise_with_bytes(&format!("{boundary}.ar_norm.norm"), &[summed, residual, norm_weight], RowCountSource::PaddedTokens, row_bytes.clone(), row_bytes, self.hidden.clone(), ACTIVATION)
        })
    }

    fn ffn(&self, ffn: &Ffn, normed: Tensor) -> Tensor {
        match ffn {
            Ffn::Dense(mlp) => mlp.forward(normed),
            Ffn::Moe { router, experts } => {
                let router_logits = op::gemm_fp32_output("moe.router", normed, *router);
                // 权重是 MXFP4，激活不量化。墙钟取负载最重的 EP rank。
                dsl::own_rank("moe.ranks", dsl::per_rank(experts.len() as u32, |rank| {
                    op::fused_moe(&format!("moe.routed_rank{rank}"), normed, normed, self.model.mxfp4_block_size, router_logits, experts[rank as usize], &self.routing, rank)
                }))
            }
        }
    }

    #[program("forward")]
    fn forward(&self) {
        let hidden_bytes = self.hidden.clone() * ACTIVATION.size_bytes();
        // token id 不计价，借 Fp32 表示每个 4 字节。
        let token_ids = dsl::input_port("token_ids", vec![Extent::BatchRows(RowCountSource::PaddedTokens)], DType::Fp32, false);
        let embedded = op::elementwise_with_bytes("embed", &[token_ids, self.embedding], RowCountSource::PaddedTokens, hidden_bytes.clone() + 4, hidden_bytes.clone(), self.hidden.clone(), ACTIVATION);
        let (mut residual, mut normed) = self.reduce_and_normalize("embed", embedded, embedded, self.layers[0].input_norm, 1);
        for (index, layer) in self.layers.iter().enumerate() {
            let next_norm = self.layers.get(index + 1).map_or(self.final_norm, |next| next.input_norm);
            (residual, normed) = dsl::in_layer(index, || {
                let attended = layer.attention.forward(normed);
                let (residual, normed) = self.reduce_and_normalize("attn", attended, residual, layer.post_attention_norm, 2);
                self.reduce_and_normalize("ffn", self.ffn(&layer.ffn, normed), residual, next_norm, 2)
            });
        }
        // 每个请求取最后一个 token：读它的 8 字节下标和一行 hidden。
        let last_tokens = op::elementwise_with_bytes("logits_select", &[normed], RowCountSource::Requests, hidden_bytes.clone() + 8, hidden_bytes, self.hidden.clone(), ACTIVATION);
        let logits = op::gemm("lm_head", last_tokens, self.lm_head.transposed(), GemmOutput::New);
        dsl::output_port("logits", vec![op::all_gather_as_all_reduce("logits_all_gather", logits, self.tensor_parallel)]);
    }
}

pub fn build(model_name: String, model: &MimoV2ModelCfg, parallel: &MimoV2VllmParallel, demand: &ExpertDemand, bridge: &PerfApiBridge) -> Result<UnisonIterwiseModel, BuildError> {
    let mut refused = None;
    let recording = dsl::record(&parallel.gpu_name, || {
        dsl::provide_row_counts(&[UNIFORM_DECODE_ROWS]);
        match MimoV2::new(model, parallel, demand) {
            Ok(network) => network.forward(),
            Err(error) => refused = Some(error),
        }
    });
    if let Some(error) = refused {
        return Err(error);
    }
    let forward = CompiledProgram::build(&recording, "forward", &model_name, LayerFolding::AllIdentical, &backend_defaults(), bridge)?;
    let (capture_sizes, max_model_len) = (sorted_capture_sizes(&parallel.cudagraph_capture_sizes), parallel.max_model_len);
    Ok(UnisonIterwiseModel {
        name: model_name,
        forward,
        batch_rule: Box::new(move |input| Ok(with_uniform_decode_rows(single_group(input, max_model_len)?.with_graph_padding(&capture_sizes)))),
        kv_cache_layout: kv_cache_layout(model, parallel.tp_size)?,
        weight_layout: None,
        gpus_per_replica: parallel.tp_size,
        attention_dp_groups: 1,
        logs_decode_kv_lens: true,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::ArchGroupInput;
    use crate::arch::mimo_v2_vllm_fp8_swa_moe as original;
    use crate::timing::routing::RoutingDistribution;
    use crate::unison::model::arch_comparison::{config_file, contexts, group, hub_file, ComparedDeployment};
    use crate::unison::model::golden::Golden;

    fn model() -> MimoV2ModelCfg {
        MimoV2ModelCfg::from_json(&config_file("mimo_v2_6_flash_rl.json")).unwrap()
    }

    fn parallel(tp_size: u16, cudagraph_capture_sizes: Vec<u32>) -> MimoV2VllmParallel {
        MimoV2VllmParallel { tp_size, max_model_len: 131_072, gpu_name: "NVIDIA B200".into(), cudagraph_capture_sizes }
    }

    fn compare(name: &str, parallel: &MimoV2VllmParallel, demand: &ExpertDemand, bridge: &PerfApiBridge) -> ComparedDeployment {
        let configs = original::build_configs(&model(), parallel, demand).unwrap();
        let before = original::build("mimo".into(), original::resolve_configs(&configs), bridge).unwrap();
        let tree = before.cost_tree();
        ComparedDeployment::new(name, before, tree, build("mimo".into(), &model(), parallel, demand, bridge).unwrap())
    }

    /// 公开 preset 的捕获尺寸。
    fn capture_sizes() -> Vec<u32> {
        [1, 2, 4, 100].into_iter().chain((8..=200).step_by(8)).collect()
    }

    /// 公开 preset（tp4，语料里的真实路由）。
    fn public(bridge: &PerfApiBridge) -> ComparedDeployment {
        let corpus = hub_file("18506fd7afbaf925da2d31821287d079fffba5a6/mimo_v26_flash_rl/vllm/diverse_100/capture/20261007/manifest.json");
        let demand = ExpertDemand::corpus(&corpus, 1, 0..model().num_moe_layers() as usize).unwrap();
        compare("公开 tp4 corpus", &parallel(4, capture_sizes()), &demand, bridge)
    }

    fn batches() -> Vec<(&'static str, Vec<ArchGroupInput>)> {
        vec![
            ("decode 补齐 37→40", vec![group(&[], &contexts(37, 900))]),
            ("decode 正好 100", vec![group(&[], &contexts(100, 3000))]),
            ("decode 200（最大捕获）", vec![group(&[], &contexts(200, 100))]),
            ("decode 201（eager）", vec![group(&[], &contexts(201, 100))]),
            ("单 token", vec![group(&[], &[7])]),
            ("prefill", vec![group(&[(0, 1500), (8192, 548)], &[])]),
            ("混合", vec![group(&[(4096, 700), (0, 90)], &contexts(24, 1000))]),
            ("只追加 1 个 token 的 prefill", vec![group(&[(6000, 1), (900, 1)], &contexts(9, 2000))]),
            ("短 append", vec![group(&[(6000, 1), (9000, 3)], &contexts(9, 2000))]),
            ("融合上限 4096", vec![group(&[(0, 4090)], &contexts(6, 2000))]),
            ("融合上限 +1", vec![group(&[(0, 4091)], &contexts(6, 2000))]),
        ]
    }

    #[test]
    fn kernels_and_layouts_match_original_arch() {
        let mut golden = Golden::open("mimo_v2/kernels_and_layouts_match_original_arch");
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(256), 7);
        let bridge = PerfApiBridge::structure_only();
        for tp_size in [1, 2, 4, 8] {
            for sizes in [capture_sizes(), Vec::new()] {
                compare(&format!("tp{tp_size} 捕获 {} 种", sizes.len()), &parallel(tp_size, sizes), &demand, &bridge).assert_same_structure(&mut golden);
            }
        }
        golden.finish();
    }

    #[test]
    fn rejects_the_inputs_the_original_rejects() {
        let mut golden = Golden::open("mimo_v2/rejects_the_inputs_the_original_rejects");
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(256), 7);
        compare("tp4", &parallel(4, capture_sizes()), &demand, &PerfApiBridge::structure_only()).assert_same_rejections(&mut golden, 131_072);
        golden.finish();
    }

    #[test]
    #[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的语料"]
    fn mimo_v2_metrics_match_original_arch() {
        let mut golden = Golden::open("mimo_v2/mimo_v2_metrics_match_original_arch");
        public(&PerfApiBridge::new().unwrap()).assert_same_metrics(&mut golden, &batches());
        golden.finish();
    }

    #[test]
    #[ignore = "需要 profile.db、Python perf_api 和本地 HF 缓存里的语料"]
    fn mimo_v2_missing_profile_rows() {
        println!("公开部署缺行：{:?}", crate::unison::model::arch_comparison::missing_profile_rows(|bridge| drop(public(bridge))));
    }

    #[test]
    #[ignore = "计时，用 --release"]
    fn mimo_v2_eval_time() {
        public(&PerfApiBridge::new().unwrap()).print_eval_time(&[&batches()[0], &batches()[6]]);
    }
}
