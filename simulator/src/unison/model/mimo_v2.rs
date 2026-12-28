//! MiMo-V2's fp8 deployment on vLLM (TP = EP): global and sliding-window layers, with a dense MLP or an MoE that has only routed experts.
//!
//! Each sublayer's output is summed over the TP group, added to the residual and normalized for the next sublayer: one launch while the
//! rows fit the fused kernel's limit, separate launches above it (vLLM's `allreduce_rms` pass). The embedding ends in the same boundary,
//! since each rank only looks up its own part of the vocabulary.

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

/// Default candidate backends of each kernel.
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
    /// Whether a fused all-reduce + norm exists for this GPU and TP size.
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

/// One rank's attention: QKV is an fp8 linear, rope rotates each head's first rotary_dim dims, value heads have their own width.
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
        // rope reads QKV, each token's position (8 bytes) and one row of cos/sin.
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

    /// Sums over the ranks, adds the residual, applies the norm of norm_weight. When split, the last two are one Triton kernel that reads
    /// separate_norm_tensors hiddens per row (sum and residual at a sublayer boundary; the embedding has no residual). Returns (new
    /// residual stream, normalized activation).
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
                // MXFP4 weights, activation not quantized. Wall time is that of the busiest EP rank.
                dsl::own_rank("moe.ranks", dsl::per_rank(experts.len() as u32, |rank| {
                    op::fused_moe(&format!("moe.routed_rank{rank}"), normed, normed, self.model.mxfp4_block_size, router_logits, experts[rank as usize], &self.routing, rank)
                }))
            }
        }
    }

    #[program("forward")]
    fn forward(&self) {
        let hidden_bytes = self.hidden.clone() * ACTIVATION.size_bytes();
        // Token ids are not priced; Fp32 stands for their 4 bytes.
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
        // The last token of each request: reads its 8-byte index and one hidden row.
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
    use std::collections::BTreeSet;

    use serde_json::{json, Value};

    use super::*;
    use crate::contract::ArchGroupInput;
    use crate::arch::mimo_v2_vllm_fp8_swa_moe as original;
    use crate::timing::routing::RoutingDistribution;
    use crate::unison::model::arch_comparison::{
        call_configs, call_ran, config_file, contexts, group, hub_file, iteration, slot_multipliers, ComparedDeployment, Evaluated,
    };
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

    /// Capture sizes of the public preset.
    fn capture_sizes() -> Vec<u32> {
        [1, 2, 4, 100].into_iter().chain((8..=200).step_by(8)).collect()
    }

    /// The public preset (tp4, real routing from the corpus).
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

    fn build_tp4() -> UnisonIterwiseModel {
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(256), 7);
        build("mimo".into(), &model(), &parallel(4, capture_sizes()), &demand, &PerfApiBridge::structure_only()).unwrap()
    }

    /// Shapes of the capture the public preset replays, at TP4.
    #[test]
    fn tp4_shapes_match_the_capture() {
        let model = build_tp4();
        let shapes = |call: &str, fields: &[&str]| call_configs(model.forward.tree(), call, fields);
        // 256 / 4 experts per rank, MXFP4 weights in groups of 32, activations not quantized.
        for rank in 0..4 {
            let fields = ["num_local_experts", "activation_format", "group_size"];
            assert_eq!(shapes(&format!("moe.routed_rank{rank}"), &fields), json!([[64, "bf16", 32]]));
        }
        // Layer 0's dense MLP: 16384 / 4 = 4096 per rank, an FP8 block with quantized inputs.
        assert_eq!(shapes("ffn.gate_up", &["n", "k", "dtype"]), json!([[8192, 4096, "fp8_e4m3"]]));
        assert_eq!(shapes("ffn.down", &["n", "k", "dtype"]), json!([[4096, 4096, "fp8_e4m3"]]));
        assert_eq!(shapes("ffn.gate_up_input_quant", &["hidden_size"]), json!([[4096]]));
        assert_eq!(shapes("ffn.down_input_quant", &["hidden_size"]), json!([[4096]]));
        assert_eq!(shapes("lm_head", &["n"]), json!([[38144]]));
        assert_eq!(shapes("moe.router", &["n", "k"]), json!([[256, 4096]]));
        // 4096 hidden bf16 columns next to an int32 token id and an int64 row index.
        assert_eq!(shapes("mimo.embed", &["input_bytes_per_token"]), json!([[8196]]));
        assert_eq!(shapes("logits_select", &["input_bytes_per_token"]), json!([[8200]]));

        // 16 query heads per rank. Global layers keep one of four KV heads (16*192 + 192 + 128 = 3392), window layers two of eight.
        let sorted = |rows: Value| rows.as_array().unwrap().iter().map(Value::to_string).collect::<BTreeSet<_>>();
        assert_eq!(sorted(shapes("attn.qkv_proj.gemm", &["n", "k"])), sorted(json!([[3392, 4096], [3712, 4096]])));
        assert_eq!(shapes("attn.o_proj", &["n", "k"]), json!([[4096, 2048]]));
        // RoPE and the V scale read the packed row, an int64 position and a 64-wide bf16 cos/sin row.
        assert_eq!(sorted(shapes("attn.rope", &["input_bytes_per_token", "output_bytes_per_token"])), sorted(json!([[6920, 6784], [7560, 7424]])));
        let cache = shapes("attn.kv_append", &["num_kv_heads", "block_size", "head_dim_v"]);
        assert_eq!(sorted(cache), sorted(json!([[1, 32, 128], [2, 16, 128]])));
        let attention = shapes("attn.attention", &["num_kv_heads", "page_size", "window", "sinks", "cuda_graph"]);
        assert_eq!(sorted(attention), sorted(json!([[1, 32, 0, false, true], [2, 16, 128, true, true]])));
    }

    /// All-reduce, residual add and norm are one kernel up to FlashInfer's 4096 rows, and three steps above it.
    #[test]
    fn reduce_and_norm_fuse_up_to_4096_rows() {
        let model = build_tp4();
        let tree = model.forward.tree();
        // The embedding boundary and both sublayer boundaries of each of the 48 layers.
        let fused = |name: &str| name.ends_with(".ar_norm.fused");
        let multipliers = slot_multipliers(tree);
        assert_eq!(tree.slots.iter().zip(multipliers).filter(|(slot, _)| fused(&slot.name)).map(|(_, times)| times).sum::<u64>(), 1 + 2 * 48);
        // Outside the kernel the norm reads the reduced row and the residual; at the embedding there is no residual.
        for (boundary, input_bytes) in [("embed", 8192), ("attn", 16384), ("ffn", 16384)] {
            assert_eq!(call_configs(tree, &format!("mimo.{boundary}.ar_norm.norm"), &["input_bytes_per_token"]), json!([[input_bytes]]));
        }
        for (rows, runs_fused) in [(4096, true), (4097, false)] {
            let evaluated = Evaluated::iterwise(&model, tree.clone(), &iteration(1, &[group(&[(0, rows)], &[])]));
            for boundary in ["embed", "attn", "ffn"] {
                let ran = ["fused", "all_reduce", "norm"].map(|part| call_ran(&evaluated, &format!("mimo.{boundary}.ar_norm.{part}")));
                assert_eq!(ran, [runs_fused, !runs_fused, !runs_fused], "{boundary} at {rows} rows");
            }
        }
    }

    #[test]
    fn full_graph_decode_launches_attention_over_the_capture_size() {
        let model = build_tp4();
        let rows = |group: ArchGroupInput| (model.batch_rule)(&iteration(1, &[group])).unwrap().resolve_row_count(UNIFORM_DECODE_ROWS);
        // The capture's sizes: 1, 2, 4, the steps of 8 up to 200, and max_num_seqs 100.
        assert_eq!([97, 3].map(|decodes| rows(group(&[], &vec![400; decodes]))), [100, 4]);
        assert_eq!(rows(group(&[(0, 50)], &[400; 7])), 0);
        // Past the largest captured size a step runs eagerly, unpadded.
        assert_eq!(rows(group(&[], &[400; 201])), 201);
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
