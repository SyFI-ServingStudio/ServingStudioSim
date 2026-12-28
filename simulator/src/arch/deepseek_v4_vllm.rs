//! DeepSeek-V4-Flash-0731 in vLLM's measured kernel granularity.
//!
//! The graph keeps seven unique layer bodies and folds the final nineteen
//! C128/C4 pairs. Attention uses the busiest DP rank, while the two EP
//! collectives retain the exact ragged per-rank token vector. Routed expert
//! compute uses one contiguous, highest-mass expert shard; popularity never
//! changes collective bytes.

use std::sync::Arc;

use anyhow::Result;

use crate::contract::kv_layout::KvCacheLayout;
use crate::contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, MhcRmsNormKernelConfig,
    MhcRmsNormKernelInput, MhcTerminalHeadKernel, MoeEpAllGatherKernel, MoeEpAllGatherKernelConfig,
    MoeEpCollectiveKernelInput, MoeEpReduceScatterKernel, MoeEpReduceScatterKernelConfig,
    SingleGemmKernel, SingleGemmKernelConfig, SingleGemmKernelInput,
};
use crate::timing::routing::RoutingDistribution;
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, DType, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, Probe, SlotInput,
};
use crate::unison::model::deepseek_v4::config::{
    check_deployment, critical_contiguous_shard, kv_cache_layout, normalize_input,
    DeepseekV4ModelCfg, DeepseekV4VllmParallel, NormalizedInput, CLAMPED_SWIGLU_BACKENDS,
    COLLECTIVE_BACKENDS, FP32_GEMM_BACKENDS, GEMM_BACKENDS, HIDDEN, MARLIN_BACKENDS, MHC_BACKENDS,
    QUANT_BACKENDS, VOCAB_SIZE,
};
use crate::unison::op::compound::Op;
use crate::worklet::{
    DeepseekV4AttentionEntry, DeepseekV4AttentionLocalWorklet,
    DeepseekV4AttentionLocalWorkletConfig, DeepseekV4AttentionLocalWorkletResolved,
    DeepseekV4MoeExpertComputeLocalWorklet, DeepseekV4MoeExpertComputeLocalWorkletConfig,
    DeepseekV4MoeExpertComputeLocalWorkletInput, DeepseekV4MoeExpertComputeLocalWorkletResolved,
    DeepseekV4MoeRouterLocalWorklet, DeepseekV4MoeRouterLocalWorkletConfig,
    DeepseekV4MoeRouterLocalWorkletInput, DeepseekV4MoeRouterLocalWorkletResolved,
    DeepseekV4SharedExpertLocalWorklet, DeepseekV4SharedExpertLocalWorkletConfig,
    DeepseekV4SharedExpertLocalWorkletInput, DeepseekV4SharedExpertLocalWorkletResolved,
};

const CYCLE_COUNT: u32 = 19;

#[derive(Clone, Copy)]
struct LayerRecipe {
    name: &'static str,
    ratio: u32,
    planner: &'static str,
    entry: DeepseekV4AttentionEntry,
    selection: &'static str,
}

const LAYER_RECIPES: [LayerRecipe; 7] = [
    LayerRecipe {
        name: "layer0_c1_planned_hash",
        ratio: 1,
        planner: "planned",
        entry: DeepseekV4AttentionEntry::Layer0Pre,
        selection: "hash",
    },
    LayerRecipe {
        name: "layer1_c1_planned_hash",
        ratio: 1,
        planner: "planned",
        entry: DeepseekV4AttentionEntry::LaterLayerFusedPostPre,
        selection: "hash",
    },
    LayerRecipe {
        name: "layer2_c4_planned_hash",
        ratio: 4,
        planner: "planned",
        entry: DeepseekV4AttentionEntry::LaterLayerFusedPostPre,
        selection: "hash",
    },
    LayerRecipe {
        name: "layer3_c128_planned_learned",
        ratio: 128,
        planner: "planned",
        entry: DeepseekV4AttentionEntry::LaterLayerFusedPostPre,
        selection: "learned",
    },
    LayerRecipe {
        name: "layer4_c4_reused_learned",
        ratio: 4,
        planner: "reused",
        entry: DeepseekV4AttentionEntry::LaterLayerFusedPostPre,
        selection: "learned",
    },
    LayerRecipe {
        name: "cycle_c128_reused_learned",
        ratio: 128,
        planner: "reused",
        entry: DeepseekV4AttentionEntry::LaterLayerFusedPostPre,
        selection: "learned",
    },
    LayerRecipe {
        name: "cycle_c4_reused_learned",
        ratio: 4,
        planner: "reused",
        entry: DeepseekV4AttentionEntry::LaterLayerFusedPostPre,
        selection: "learned",
    },
];

#[derive(Clone)]
pub struct DeepseekV4LayerConfig {
    attention: DeepseekV4AttentionLocalWorkletConfig,
    router: DeepseekV4MoeRouterLocalWorkletConfig,
    dispatch: MoeEpAllGatherKernelConfig,
    shared: DeepseekV4SharedExpertLocalWorkletConfig,
    expert: DeepseekV4MoeExpertComputeLocalWorkletConfig,
    combine: MoeEpReduceScatterKernelConfig,
    finalize: ElementwiseKernelConfig,
}

pub struct DeepseekV4VllmConfigs {
    ep_size: u16,
    layers: Vec<DeepseekV4LayerConfig>,
    lm_head: SingleGemmKernelConfig,
    terminal_mhc_head: MhcRmsNormKernelConfig,
    kv_cache_layout: KvCacheLayout,
}

pub struct DeepseekV4LayerResolved {
    attention: DeepseekV4AttentionLocalWorkletResolved,
    router: DeepseekV4MoeRouterLocalWorkletResolved,
    dispatch: MoeEpAllGatherKernelConfig,
    shared: DeepseekV4SharedExpertLocalWorkletResolved,
    expert: DeepseekV4MoeExpertComputeLocalWorkletResolved,
    combine: MoeEpReduceScatterKernelConfig,
    finalize: ElementwiseKernelConfig,
}

pub struct DeepseekV4VllmResolved {
    ep_size: u16,
    layers: Vec<DeepseekV4LayerResolved>,
    lm_head: SingleGemmKernelConfig,
    terminal_mhc_head: MhcRmsNormKernelConfig,
    kv_cache_layout: KvCacheLayout,
}

pub fn build_configs(
    model: &DeepseekV4ModelCfg,
    parallel: &DeepseekV4VllmParallel,
    routing: &RoutingDistribution,
) -> std::result::Result<DeepseekV4VllmConfigs, BuildError> {
    check_deployment(parallel, routing)?;
    let local_ppm = critical_contiguous_shard(routing.ppm(), usize::from(parallel.ep_size));
    let layers = LAYER_RECIPES
        .iter()
        .map(|recipe| layer_config(model, parallel, recipe, local_ppm.clone()))
        .collect();
    Ok(DeepseekV4VllmConfigs {
        ep_size: parallel.ep_size,
        layers,
        lm_head: SingleGemmKernelConfig {
            backends: vec!["torch_linear"],
            gpu_name: parallel.gpu_name.clone(),
            n: model.vocab_size.clone(),
            k: model.hidden_size.clone(),
            dtype: DType::Bf16,
        },
        terminal_mhc_head: MhcRmsNormKernelConfig {
            backends: MHC_BACKENDS.to_vec(),
            gpu_name: parallel.gpu_name.clone(),
            hidden_size: model.hidden_size.clone(),
            hc_mult: model.hc_mult,
            hidden_dtype: DType::Bf16,
        },
        kv_cache_layout: kv_cache_layout(model),
    })
}

fn layer_config(
    model: &DeepseekV4ModelCfg,
    parallel: &DeepseekV4VllmParallel,
    recipe: &LayerRecipe,
    local_ppm: Vec<u32>,
) -> DeepseekV4LayerConfig {
    let gpu = parallel.gpu_name.clone();
    DeepseekV4LayerConfig {
        attention: DeepseekV4AttentionLocalWorkletConfig {
            entry: recipe.entry,
            compress_ratio: recipe.ratio,
            planner_mode: recipe.planner.into(),
            serialize_streams: parallel.serialize_streams,
            max_model_len: model.max_model_len,
            max_num_batched_tokens: parallel.max_num_batched_tokens,
            hidden_size: model.hidden_size.clone(),
            hc_mult: model.hc_mult,
            num_attention_heads: model.num_attention_heads.clone(),
            num_kv_heads: model.num_kv_heads.clone(),
            head_dim: model.head_dim.clone(),
            rope_dim: model.rope_dim.clone(),
            q_lora_rank: model.q_lora_rank.clone(),
            o_lora_rank: model.o_lora_rank.clone(),
            o_groups: model.o_groups.clone(),
            index_num_heads: model.index_num_heads.clone(),
            index_head_dim: model.index_head_dim.clone(),
            selected_k: model.selected_k,
            activation_dtype: DType::Bf16,
            projection_dtype: DType::Fp8E4m3,
            cache_dtype: DType::Fp8E4m3,
            gpu_name: gpu.clone(),
            mhc_backends: MHC_BACKENDS.to_vec(),
            quant_backends: QUANT_BACKENDS.to_vec(),
            gemm_backends: GEMM_BACKENDS.to_vec(),
            fp32_gemm_backends: FP32_GEMM_BACKENDS.to_vec(),
            fused_q_kv_rmsnorm_backends: vec!["vllm_triton"],
            qnorm_rope_kv_insert_backends: vec!["vllm_cuda"],
            compressor_store_backends: vec!["vllm_cutedsl"],
            indexer_compressor_store_backends: vec!["vllm_triton"],
            sparse_prefill_backends: vec!["vllm_flashmla_bf16"],
            sparse_decode_backends: vec!["vllm_flashmla_fp8_cudagraph"],
            inverse_rope_quant_backends: vec!["vllm_triton"],
            indexer_q_rope_quant_backends: vec!["vllm_cutedsl_fp8"],
            indexer_prefill_logits_backends: vec!["vllm_deepgemm_fp8"],
            indexer_prefill_topk_backends: vec!["vllm_cuda"],
            indexer_decode_logits_backends: vec!["deepgemm_fp8"],
            indexer_decode_topk_backends: vec!["vllm_fork_cuda"],
        },
        router: DeepseekV4MoeRouterLocalWorkletConfig {
            hidden_size: model.hidden_size.clone(),
            num_experts: model.num_experts.clone(),
            hidden_dtype: DType::Bf16,
            gpu_name: gpu.clone(),
            hc_mult: model.hc_mult,
            mhc_backends: MHC_BACKENDS.to_vec(),
            gate_backends: FP32_GEMM_BACKENDS.to_vec(),
        },
        dispatch: MoeEpAllGatherKernelConfig {
            backends: COLLECTIVE_BACKENDS.to_vec(),
            gpu_name: gpu.clone(),
            num_gpus: u32::from(parallel.ep_size),
            hidden_size: model.hidden_size.clone(),
            num_experts: model.num_experts.clone(),
            hidden_dtype: DType::Bf16,
            router_dtype: DType::Fp32,
            fabric: "nvlink".into(),
            max_total_tokens: 8192,
        },
        shared: DeepseekV4SharedExpertLocalWorkletConfig {
            hidden_size: model.hidden_size.clone(),
            intermediate_size: model.expert_intermediate.clone(),
            num_shared_experts: model.num_shared_experts,
            hidden_dtype: DType::Bf16,
            gpu_name: gpu.clone(),
            quant_backends: QUANT_BACKENDS.to_vec(),
            gemm_backends: GEMM_BACKENDS.to_vec(),
            activation_backends: CLAMPED_SWIGLU_BACKENDS.to_vec(),
        },
        expert: DeepseekV4MoeExpertComputeLocalWorkletConfig {
            hidden_size: model.hidden_size.clone(),
            intermediate_size: model.expert_intermediate.clone(),
            selection_mode: recipe.selection.into(),
            num_experts: model.num_experts.clone(),
            top_k: model.top_k,
            hash_vocab_size: if recipe.selection == "hash" {
                VOCAB_SIZE
            } else {
                0
            },
            hidden_dtype: DType::Bf16,
            local_ppm,
            gpu_name: gpu.clone(),
            selection_backends: vec!["vllm_cuda"],
            align_backends: vec!["vllm_cuda"],
            marlin_backends: MARLIN_BACKENDS.to_vec(),
            activation_backends: vec!["vllm_inductor"],
            zero_fill_backends: vec!["torch"],
            sum_backends: vec!["vllm_cuda"],
        },
        combine: MoeEpReduceScatterKernelConfig {
            backends: COLLECTIVE_BACKENDS.to_vec(),
            gpu_name: gpu,
            num_gpus: u32::from(parallel.ep_size),
            hidden_size: model.hidden_size.clone(),
            dtype: DType::Bf16,
            fabric: "nvlink".into(),
            max_total_tokens: 8192,
            extra_total_tokens: Vec::new(),
        },
        finalize: ElementwiseKernelConfig {
            backends: vec!["torch"],
            gpu_name: parallel.gpu_name.clone(),
            input_bytes_per_token: (2 * HIDDEN * 2).into(),
            output_bytes_per_token: (HIDDEN * 2).into(),
        },
    }
}

pub fn resolve_configs(configs: &DeepseekV4VllmConfigs) -> DeepseekV4VllmResolved {
    DeepseekV4VllmResolved {
        ep_size: configs.ep_size,
        layers: configs
            .layers
            .iter()
            .map(|config| DeepseekV4LayerResolved {
                attention: DeepseekV4AttentionLocalWorklet::resolve_config(&config.attention),
                router: DeepseekV4MoeRouterLocalWorklet::resolve_config(&config.router),
                dispatch: config.dispatch.clone(),
                shared: DeepseekV4SharedExpertLocalWorklet::resolve_config(&config.shared),
                expert: DeepseekV4MoeExpertComputeLocalWorklet::resolve_config(&config.expert),
                combine: config.combine.clone(),
                finalize: config.finalize.clone(),
            })
            .collect(),
        lm_head: configs.lm_head.clone(),
        terminal_mhc_head: configs.terminal_mhc_head.clone(),
        kv_cache_layout: configs.kv_cache_layout.clone(),
    }
}

struct DeepseekV4LayerBody {
    name: String,
    attention: DeepseekV4AttentionLocalWorklet,
    router: DeepseekV4MoeRouterLocalWorklet,
    dispatch: Op<MoeEpAllGatherKernel>,
    shared: DeepseekV4SharedExpertLocalWorklet,
    expert: DeepseekV4MoeExpertComputeLocalWorklet,
    combine: Op<MoeEpReduceScatterKernel>,
    finalize: Op<ElementwiseKernel>,
}

impl DeepseekV4LayerBody {
    fn build(
        name: String,
        resolved: DeepseekV4LayerResolved,
        bridge: &PerfApiBridge,
    ) -> std::result::Result<Self, BuildError> {
        let dispatch_name = format!("{name}.moe.dispatch_ep_all_gather");
        let combine_name = format!("{name}.moe.combine_ep_reduce_scatter");
        let finalize_name = format!("{name}.moe.shared_routed_add");
        Ok(Self {
            name: name.clone(),
            attention: DeepseekV4AttentionLocalWorklet::build(
                format!("{name}.attention"),
                resolved.attention,
                bridge,
            )?,
            router: DeepseekV4MoeRouterLocalWorklet::build(
                format!("{name}.moe.router"),
                resolved.router,
                bridge,
            )?,
            dispatch: Op::new(
                dispatch_name.clone(),
                Arc::new(MoeEpAllGatherKernel::build(
                    dispatch_name,
                    resolved.dispatch,
                    bridge,
                )?),
            ),
            shared: DeepseekV4SharedExpertLocalWorklet::build(
                format!("{name}.moe.shared_expert"),
                resolved.shared,
                bridge,
            )?,
            expert: DeepseekV4MoeExpertComputeLocalWorklet::build(
                format!("{name}.moe.routed_expert"),
                resolved.expert,
                bridge,
            )?,
            combine: Op::new(
                combine_name.clone(),
                Arc::new(MoeEpReduceScatterKernel::build(
                    combine_name,
                    resolved.combine,
                    bridge,
                )?),
            ),
            finalize: Op::new(
                finalize_name.clone(),
                Arc::new(ElementwiseKernel::build(
                    finalize_name,
                    resolved.finalize,
                    bridge,
                )?),
            ),
        })
    }

    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Labeled {
            label: self.name.clone(),
            child: Box::new(CostNode::Sum(vec![
                self.attention.compile(builder),
                self.router.compile(builder),
                self.dispatch.compile(builder),
                self.shared.compile(builder),
                self.expert.compile(builder),
                self.combine.compile(builder),
                self.finalize.compile(builder),
            ])),
        }
    }

    fn eval(&self, input: &NormalizedInput, evaluator: &mut Evaluator) {
        self.attention.eval(&input.attention, evaluator);
        self.router.eval(
            &DeepseekV4MoeRouterLocalWorkletInput {
                num_local_tokens: input.local_tokens,
            },
            evaluator,
        );
        eval_or_zero(
            &self.dispatch,
            MoeEpCollectiveKernelInput {
                per_rank_tokens: input.per_rank_tokens.clone(),
            },
            input.gathered_tokens == 0,
            evaluator,
        );
        self.shared.eval(
            &DeepseekV4SharedExpertLocalWorkletInput {
                num_local_tokens: input.local_tokens,
            },
            evaluator,
        );
        self.expert.eval(
            &DeepseekV4MoeExpertComputeLocalWorkletInput {
                num_gathered_tokens: input.gathered_tokens,
            },
            evaluator,
        );
        eval_or_zero(
            &self.combine,
            MoeEpCollectiveKernelInput {
                per_rank_tokens: input.per_rank_tokens.clone(),
            },
            input.gathered_tokens == 0,
            evaluator,
        );
        eval_or_zero(
            &self.finalize,
            ElementwiseKernelInput {
                num_tokens: input.local_tokens,
            },
            input.local_tokens == 0,
            evaluator,
        );
    }
}

pub struct DeepseekV4VllmModel {
    name: String,
    ep_size: u16,
    layers: Vec<DeepseekV4LayerBody>,
    terminal_mhc_head: Op<MhcTerminalHeadKernel>,
    lm_head: Op<SingleGemmKernel>,
    kv_cache_layout: KvCacheLayout,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
}

pub fn build(
    name: String,
    resolved: DeepseekV4VllmResolved,
    bridge: &PerfApiBridge,
) -> std::result::Result<DeepseekV4VllmModel, BuildError> {
    let layers = LAYER_RECIPES
        .iter()
        .zip(resolved.layers)
        .map(|(recipe, layer)| {
            DeepseekV4LayerBody::build(format!("{name}.{}", recipe.name), layer, bridge)
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let head_name = format!("{name}.terminal_lm_head");
    let terminal_name = format!("{name}.terminal_mhc_head");
    let mut model = DeepseekV4VllmModel {
        name,
        ep_size: resolved.ep_size,
        layers,
        terminal_mhc_head: Op::new(
            terminal_name.clone(),
            Arc::new(MhcTerminalHeadKernel::build(
                terminal_name,
                resolved.terminal_mhc_head,
                bridge,
            )?),
        ),
        lm_head: Op::new(
            head_name.clone(),
            Arc::new(SingleGemmKernel::build(
                head_name,
                resolved.lm_head,
                bridge,
            )?),
        ),
        kv_cache_layout: resolved.kv_cache_layout,
        cost_flat: Vec::new(),
        n_slots: 0,
    };
    let tree = model.cost_tree();
    model.cost_flat = tree.flatten();
    model.n_slots = tree.n_slots();
    Ok(model)
}

impl DeepseekV4VllmModel {
    pub fn cost_tree(&self) -> CostTree {
        let mut builder = CostTreeBuilder::new();
        let mut prefix = self.layers[..5]
            .iter()
            .map(|layer| layer.compile(&mut builder))
            .collect::<Vec<_>>();
        let cycle = CostNode::Scale {
            n: CYCLE_COUNT,
            child: Box::new(CostNode::Sum(vec![
                self.layers[5].compile(&mut builder),
                self.layers[6].compile(&mut builder),
            ])),
        };
        prefix.push(cycle);
        prefix.push(self.terminal_mhc_head.compile(&mut builder));
        prefix.push(self.lm_head.compile(&mut builder));
        let root = CostNode::Labeled {
            label: format!(
                "{} (DeepseekV4VllmModel) [EP{}; 5 unique layers + 19 C128/C4 cycles]",
                self.name, self.ep_size
            ),
            child: Box::new(CostNode::Sum(prefix)),
        };
        builder.finish(root)
    }

    fn eval_into(&self, batch: &UnifiedArchInput, evaluator: &mut Evaluator) {
        let input = normalize_input(batch, self.ep_size)
            .unwrap_or_else(|reason| panic!("invalid DeepSeek V4 input: {reason}"));
        for layer in &self.layers {
            layer.eval(&input, evaluator);
        }
        eval_or_zero(
            &self.terminal_mhc_head,
            MhcRmsNormKernelInput {
                num_tokens: input.logits_tokens,
            },
            input.logits_tokens == 0,
            evaluator,
        );
        eval_or_zero(
            &self.lm_head,
            SingleGemmKernelInput {
                m: input.logits_tokens,
            },
            input.logits_tokens == 0,
            evaluator,
        );
    }
}

impl IterwiseUnifiedModel for DeepseekV4VllmModel {
    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        let input = normalize_input(batch, self.ep_size)?;
        self.layers
            .iter()
            .try_for_each(|layer| layer.attention.check_input(&input.attention))
    }

    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        slots.clear();
        slots.resize(self.n_slots, LeafMetrics::ZERO);
        let mut evaluator = Evaluator::new(slots);
        self.eval_into(batch, &mut evaluator);
        debug_assert_eq!(evaluator.filled(), self.n_slots);
        CostTree::aggregate(&self.cost_flat, slots, scratch)
    }
    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        slots.clear();
        slots.resize(self.n_slots, LeafMetrics::ZERO);
        let mut evaluator = Evaluator::with_inputs(slots, inputs);
        self.eval_into(batch, &mut evaluator);
        debug_assert_eq!(evaluator.filled(), self.n_slots);
        CostTree::aggregate(&self.cost_flat, slots, scratch)
    }
    fn cost_log_manifest(&self) -> CostManifest {
        self.cost_tree().manifest()
    }
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }
    fn gpus_per_replica(&self) -> u16 {
        self.ep_size
    }
    fn num_attn_dp_groups(&self) -> u16 {
        self.ep_size
    }
    fn num_attn_shards(&self) -> u16 {
        1
    }
}

fn eval_or_zero<K>(op: &Op<K>, input: K::Input, zero: bool, evaluator: &mut Evaluator)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput>,
{
    if zero {
        evaluator.push(LeafMetrics::ZERO, || input.into());
    } else {
        op.eval(&input, evaluator);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch_selector::config::ModelSpec;
    use crate::contract::ArchGroupInput;
    use crate::unison::model::deepseek_v4::config::NUM_EXPERTS;
    use std::path::Path;

    #[test]
    fn ragged_dp_input_preserves_collective_topology_and_lowers_only_the_busiest_attention_rank() {
        let groups = vec![
            ArchGroupInput {
                batch_tokens: 4,
                prefill_tokens: 4,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(8, 4)],
                decode_kv_lens: vec![],
                total_kv_len: 0,
            },
            ArchGroupInput {
                batch_tokens: 2,
                prefill_tokens: 0,
                decode_tokens: 2,
                prefill_chunk_pairs: vec![],
                decode_kv_lens: vec![31, 63],
                total_kv_len: 94,
            },
            ArchGroupInput::default(),
            ArchGroupInput {
                batch_tokens: 3,
                prefill_tokens: 3,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(0, 3)],
                decode_kv_lens: vec![],
                total_kv_len: 0,
            },
        ];
        let normalized = normalize_input(
            &UnifiedArchInput {
                redistributed_prefix_tokens: Vec::new(),
                groups,
                tokens_per_source_rank: vec![4, 2, 0, 3],
                back_pass: None,
            },
            4,
        )
        .unwrap();
        assert_eq!(normalized.per_rank_tokens, [4, 2, 0, 3]);
        assert_eq!(normalized.gathered_tokens, 9);
        assert_eq!(normalized.local_tokens, 4);
        assert_eq!(normalized.attention.prefill_query_context_pairs, [(4, 12)]);
    }

    #[test]
    fn popularity_selects_one_real_contiguous_shard_without_reordering_experts() {
        let mut ppm = vec![1; 256];
        ppm[128] = 100;
        ppm[191] = 50;
        assert_eq!(critical_contiguous_shard(&ppm, 4), ppm[128..192]);
        assert_eq!(critical_contiguous_shard(&ppm, 8), ppm[128..160]);
    }

    fn model_cfg() -> DeepseekV4ModelCfg {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/model/config/deepseek_v4_flash_0731.json"
        );
        let spec = ModelSpec {
            model_config: path.to_string(),
            num_layers: None,
            sim_num_layers: None,
            fp8: true,
            unison: false,
        };
        DeepseekV4ModelCfg::from_json(Path::new(path), &spec).unwrap()
    }

    fn parallel(ep_size: u16, gpu_name: &str) -> DeepseekV4VllmParallel {
        DeepseekV4VllmParallel {
            ep_size,
            nvl_num_gpu: ep_size,
            gpu_name: gpu_name.to_string(),
            serialize_streams: false,
            max_num_batched_tokens: 8192,
        }
    }

    #[test]
    fn any_ep_group_that_shards_the_experts_on_one_nvlink_domain_builds() {
        let model = model_cfg();
        let routing = RoutingDistribution::uniform(NUM_EXPERTS);
        for (ep_size, gpu_name) in [(2, "NVIDIA H200"), (4, "NVIDIA H100"), (8, "NVIDIA B200")] {
            let configs = build_configs(&model, &parallel(ep_size, gpu_name), &routing).unwrap();
            let layer = &configs.layers[0];
            assert_eq!(layer.dispatch.num_gpus, u32::from(ep_size));
            assert_eq!(layer.combine.num_gpus, u32::from(ep_size));
            assert_eq!(layer.expert.local_ppm.len(), 256 / usize::from(ep_size));
            let bridge = PerfApiBridge::new_uninit_for_test();
            bridge.enable_enumerate();
            let built = build("dsv4".to_string(), resolve_configs(&configs), &bridge).unwrap();
            assert_eq!(built.gpus_per_replica(), ep_size);
            assert_eq!(built.num_attn_dp_groups(), ep_size);
        }
    }

    #[test]
    fn kv_cache_layout_reproduces_vllms_packed_groups() {
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let layout = kv_cache_layout(&model_cfg());
        let padded = |name: &str| {
            let part = layout.parts.iter().find(|part| part.name == name).unwrap();
            (
                part.bytes_per_entry,
                part.overhead.padded_bytes_per_entry.unwrap(),
            )
        };
        // The full group's page is the pool's block: 3,915 B per token.
        assert_eq!(layout.engine.fixed_device_bytes, 1_002_240);
        assert_eq!(
            layout.per_token_bytes(),
            (21 * 584 + 21 * 132) / 4 + 20 * 584 / 128
        );
        assert_eq!(padded("c4_kv"), (21 * 584, 21 * 585));
        assert_eq!(padded("c4_indexer"), (21 * 132, 21 * 135));
        assert_eq!(padded("c128_kv"), (20 * 584, 20 * 864));
        // Two SWA groups of 64-token blocks, one C4-state group of 4-token
        // blocks, one C128-state group of 8-token blocks.
        assert_eq!(padded("swa"), (43 * 584, 2 * 1_002_240 / 64));
        assert_eq!(
            padded("c4_compressor_state"),
            (21 * (8192 + 2048), 1_002_240 / 4)
        );
        assert_eq!(padded("c128_compressor_state"), (20 * 4096, 1_002_240 / 8));

        // The fork's "Maximum concurrency for 1,048,576 tokens per request" at
        // 82.36 GiB per rank: 8.19x with async scheduling (two batches of 8192
        // tokens in flight), 11.84x without.
        let budget = (82.36 * f64::from(1u32 << 30)) as u64;
        for (in_flight, logged) in [(2 * 8192, 8.19), (8192, 11.84)] {
            let options = KvAccountingOptions {
                max_in_flight_tokens: Some(in_flight),
                ..Default::default()
            };
            let accounting = KvAccounting::resolve(&layout, options, budget).unwrap();
            let concurrency = accounting.concurrency_at(1 << 20);
            assert!(
                (concurrency / logged - 1.0).abs() < 0.005,
                "{concurrency} vs {logged}"
            );
        }
    }

    #[test]
    fn ep_groups_without_collectives_uneven_shards_or_off_nvlink_fail() {
        let model = model_cfg();
        let routing = RoutingDistribution::uniform(NUM_EXPERTS);
        for ep_size in [0, 1, 3, 6] {
            assert!(build_configs(&model, &parallel(ep_size, "NVIDIA H200"), &routing).is_err());
        }
        let mut multi_node = parallel(8, "NVIDIA H200");
        multi_node.nvl_num_gpu = 4;
        assert!(build_configs(&model, &multi_node, &routing).is_err());
    }
}
