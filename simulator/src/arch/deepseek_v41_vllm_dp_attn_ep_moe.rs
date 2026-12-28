//! DeepSeek-V4.1-Flash under vLLM data-parallel attention with expert-parallel
//! MoE on B200 (`--data-parallel-size 4 --enable-expert-parallel`, TP1;
//! DP4/EP4 capture `logs/20261106_0_dsv41_dspark_capture/profile_dp4ep4_*`,
//! `phase1_split.md` §1.3, §3, §6.2).
//!
//! Every DP rank is its own engine core with its own scheduler and KV cache,
//! so a request lives on one rank. Each rank runs the prologue (embedding,
//! Engram hash), all 64 attention heads, the Engram blocks and lookups, the
//! whole shared expert and the full-vocabulary lm_head on its own tokens at
//! TP1 — the TP arch's leaves ([`deepseek_v41_vllm`]) at TP1/EP1 shapes, with
//! no TP all-reduce and no logits gather. Only the routed experts are split,
//! 384 / 4 per rank, behind an MXFP8 all-gatherv and a bf16 reduce-scatterv
//! ([`DeepseekV41MoeFfnDpEpWorklet`]).
//!
//! Ranks synchronise only at those two collectives, so each segment between
//! them is a `Max` over ranks of that rank's whole segment, each rank costed
//! with its own requests and KV:
//!
//! ```text
//! Max_r [prologue, layer-0 attention, layer-0 FFN up to the dispatch, Engram lookups]
//! layer-0 exchange (all_gatherv -> experts -> reduce_scatterv)
//! for layer in 1..40:
//!     Max_r [previous add, Engram block?, attention, FFN up to the dispatch]
//!     exchange
//! Max_r [last add, head]
//! ```
//!
//! (The previous layer's shared + routed add is its own `Max_r` right after the
//! exchange, a slight over-estimate of the max-of-sums when ranks differ.)
//!
//! Step shape ([`normalize_dp_steps`], `v1/worker/gpu/dp_utils.py`
//! `sync_cudagraph_and_dp_padding`): each rank's batch is a TP-arch
//! [`DeepseekV41Step`]; a rank with nothing scheduled runs vLLM's one-token
//! dummy batch so the collectives complete. If any rank must run eager, every
//! rank runs eager on its own rows and the collectives are ragged; a FULL
//! decode graph only when every rank is a uniform decode, padded to the
//! busiest rank's FULL request count; otherwise every rank pads to the
//! busiest rank's PIECEWISE size, so the collectives move `4 x padded` rows;
//! the routed experts see only the scheduled ones (padding rows route to id -1,
//! an idle rank's dummy batch is all padding). FULL
//! graphs keep the attention aux stream and, at <= 16 rows, the mHC overlap
//! path, evaluated per rank on that rank's rows. Bounded replay
//! ([`BoundedReplay`]) runs on every rank when it runs on any, each rank's
//! replay batch padded to the busiest one's replay graph.
//!
//! Layer folding is the TP arch's ([`fold_layers`]): equal layer kinds share
//! one body under `Scale{n}`; each body is one whole layer's DP segments.

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;

use crate::arch_selector::config::ModelSpec;
use crate::contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::arch::deepseek_v41_vllm::{
    DeepseekV41LayerConfig, DeepseekV41ReplayConfig, PlanNode, fold_layers, index_plan,
    layer_config,
};
use crate::unison::model::deepseek_v41::config::{
    BoundedReplay, DeepseekV41CudaGraphs, DeepseekV41ModelCfg, DeepseekV41VllmParallel,
    EngineRules, LayerInput, LayerKind, mark_deepinfer_schedules,
};
use crate::contract::kv_layout::KvCacheLayout;
use crate::unison::op::compound::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::{ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput};
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, SlotInput,
};
use crate::worklet::deepseek_v41_attention_tp::DeepseekV41AttentionDeepInfer;
use crate::unison::op::compound::dspark_markov_step::eval_or_zero;
use crate::unison::model::deepseek_v41::config::DeepseekV41AttentionTpWorkletInput;
use crate::worklet::{
    DeepseekV41AttentionTpWorklet, DeepseekV41AttentionTpWorkletConfig,
    DeepseekV41AttentionTpWorkletResolved, DeepseekV41EngramPrefetchLocalWorklet,
    DeepseekV41EngramPrefetchLocalWorkletConfig, DeepseekV41EngramPrefetchLocalWorkletInput,
    DeepseekV41EngramPrefetchLocalWorkletResolved, DeepseekV41EngramTpWorklet,
    DeepseekV41EngramTpWorkletConfig, DeepseekV41EngramTpWorkletInput,
    DeepseekV41EngramTpWorkletResolved, DeepseekV41HeadTpWorklet, DeepseekV41HeadTpWorkletConfig,
    DeepseekV41HeadTpWorkletInput, DeepseekV41HeadTpWorkletResolved,
    DeepseekV41MegaMoeFfnDpEpWorklet, DeepseekV41MegaMoeFfnDpEpWorkletConfig,
    DeepseekV41MegaMoeFfnDpEpWorkletResolved, DeepseekV41MoeFfnDpEpWorklet,
    DeepseekV41MoeFfnDpEpWorkletConfig, DeepseekV41MoeFfnDpEpWorkletResolved,
    DeepseekV41PrologueTpWorklet, DeepseekV41PrologueTpWorkletConfig,
    DeepseekV41PrologueTpWorkletInput, DeepseekV41PrologueTpWorkletResolved,
};
use crate::unison::model::deepseek_v41::config as deepseek_v41_config;
use crate::unison::model::deepseek_v41::data_parallel::{
    COLLECTIVE_BACKENDS, DEEPINFER_BACKTRACKING_TOKENS, DEEPINFER_BLOCK_SIZE,
    DEEPINFER_CANDIDATE_BLOCK_MAX_BACKENDS, DEEPINFER_DECODE_ATTN_BACKENDS,
    DEEPINFER_ENGRAM_GATE_BACKENDS, DEEPINFER_GEMM_BACKENDS,
    DEEPINFER_INDEX_DECODE_LOGITS_BACKENDS, DEEPINFER_INDEX_LOGITS_BACKENDS, DEEPINFER_KV_BACKENDS,
    DEEPINFER_LM_HEAD_BACKENDS, DEEPINFER_MEGA_GATE_BACKENDS, DEEPINFER_MEGA_MHC_BACKENDS,
    DEEPINFER_MEGA_MOE_BACKENDS, DEEPINFER_MEMCPY_BACKENDS, DEEPINFER_MHC_UNFUSED_BACKENDS,
    DEEPINFER_PREFILL_ATTN_BACKENDS, DEEPINFER_TOPK_BACKENDS, DEEPINFER_WO_A_BACKENDS, DP_SIZE,
    DeepInferEngine, DeepseekV41VllmDpParallel, DpLayerInput, DpStep, ENGRAM_TABLE_ROWS_TP1,
    engine_rules, ffn_rank_input, fit_failed, normalize_ranks,
};

/// DeepInfer's HF loader (`hugging_face/config.py` defaults, a679bb8) sets
/// `use_qnorm: False` and no field of the checkpoint's config overrides it, so
/// `attn.py` builds the prefill attention with `enable_q_norm=False`
/// (job 22878's capture: every `fwd_kernel` instance is `Config{...,64,false}`).
pub(crate) const DEEPINFER_Q_B_NORM: bool = false;
/// One body layer's configs: the TP arch's at TP1, with the DP FFN.
#[derive(Clone)]
pub struct DeepseekV41DpLayerConfig {
    pub layers: Vec<u32>,
    pub engram: Option<DeepseekV41EngramTpWorkletConfig>,
    pub attention: DeepseekV41AttentionTpWorkletConfig,
    /// The vLLM FFN; under DeepInfer it only carries the geometry.
    pub ffn: DeepseekV41MoeFfnDpEpWorkletConfig,
    /// `Some` under DeepInfer: the mega MoE FFN that replaces [`Self::ffn`].
    pub mega: Option<DeepseekV41MegaMoeFfnDpEpWorkletConfig>,
}

pub struct DeepseekV41VllmDpConfigs {
    pub prologue: DeepseekV41PrologueTpWorkletConfig,
    /// `None` with the Engram fetch priced out (DeepInfer `engram_fetch: false`).
    pub engram_prefetch: Option<DeepseekV41EngramPrefetchLocalWorkletConfig>,
    pub layer0: DeepseekV41DpLayerConfig,
    /// Bodies of layers 1..40, in first-visit order of `plan`.
    pub bodies: Vec<DeepseekV41DpLayerConfig>,
    plan: Vec<PlanNode>,
    pub head: DeepseekV41HeadTpWorkletConfig,
    /// One DP rank's cache: the TP arch's layout at TP1.
    pub kv_cache_layout: KvCacheLayout,
    /// `Some` with `decoder_swa_bounded_replay` on: the TP arch's boundary,
    /// run by every rank.
    pub replay: Option<DeepseekV41ReplayConfig>,
    /// Per body: evaluated on the replay batch.
    pub late_bodies: Vec<bool>,
    /// Each rank's captured graphs, decode query length 1 (no speculation).
    pub graphs: DeepseekV41CudaGraphs,
}

pub fn build_configs(
    model: &DeepseekV41ModelCfg,
    parallel: &DeepseekV41VllmDpParallel,
    demand: &ExpertDemand,
) -> std::result::Result<DeepseekV41VllmDpConfigs, BuildError> {
    let EngineRules {
        replay: rule,
        kv_cache_layout,
        graphs,
    } = engine_rules(model, parallel, demand)?;
    let dp_size = parallel.dp_size;
    let layer0_kind = model.layer_kind(0);
    // The rank-local recipe: the TP arch's per-layer configs at TP1, with the
    // routed experts split over the DP group.
    let local = DeepseekV41VllmParallel {
        tp_size: 1,
        ep_size: dp_size,
        gpu_name: parallel.gpu_name.clone(),
        serialize_streams: false,
        decoder_swa_bounded_replay: false,
        max_model_len: parallel.max_model_len,
        max_num_batched_tokens: parallel.max_num_batched_tokens,
        cudagraph_capture_sizes: parallel.cudagraph_capture_sizes.clone(),
    };
    // A rank's rows: its scheduled tokens, or the graph it pads to.
    let max_rank_tokens = parallel.max_num_batched_tokens.max(graphs.max_tokens());
    let dp_layer = |kind: LayerKind, layers: Vec<u32>| {
        let mut tp1 = layer_config(model, &local, demand, kind, layers);
        if parallel.deepinfer.is_some() {
            deepinfer_backends(&mut tp1, model, &kind, max_rank_tokens);
        }
        let mut layer = dp_layer_config(tp1, max_rank_tokens);
        if let Some(engine) = &parallel.deepinfer {
            layer.mega = Some(
                mega_ffn_config(&layer.ffn, &layer.layers, engine, max_rank_tokens)
                    .expect("every layer's demand was checked above"),
            );
        }
        layer
    };
    let mut tail: Vec<(u32, LayerKind)> = (1..model.num_layers)
        .map(|layer| (layer, model.layer_kind(layer)))
        .collect();
    if parallel.deepinfer.is_some() {
        mark_deepinfer_schedules(&mut tail);
    }
    let mut bodies = Vec::new();
    let plan = index_plan(&fold_layers(&tail), &mut |kind, layers| {
        bodies.push(dp_layer(kind, layers.to_vec()));
        bodies.len() - 1
    });
    let gpu = parallel.gpu_name.clone();
    let (replay, late_bodies) = if let Some(rule) = rule {
        let late_bodies = bodies
            .iter()
            .map(|body: &DeepseekV41DpLayerConfig| rule.is_late(&body.layers))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let cut_body = bodies
            .iter()
            .position(|body| body.layers == [rule.cut_layer])
            .ok_or_else(|| {
                fit_failed(format!(
                    "decoder SWA bounded replay: cut layer {} shares its body",
                    rule.cut_layer
                ))
            })?;
        let write_kv = bodies[cut_body].attention.clone();
        // DeepInfer rebuilds `kv_swa_full_index` for the compact rows at the cut.
        if let Some(di) = bodies[cut_body].attention.deepinfer.as_mut() {
            di.builds_swa_index = true;
        }
        (
            Some(DeepseekV41ReplayConfig::new(
                rule, cut_body, write_kv, model, &gpu,
            )),
            late_bodies,
        )
    } else {
        (None, vec![false; bodies.len()])
    };
    Ok(DeepseekV41VllmDpConfigs {
        prologue: DeepseekV41PrologueTpWorkletConfig {
            tp_size: 1,
            hidden_size: model.hidden_size.into(),
            engram_num_heads: model.engram_hash_heads,
            metadata_bytes_per_token: None,
            gpu_name: gpu.clone(),
            all_reduce_backends: deepseek_v41_config::ALL_REDUCE_BACKENDS.to_vec(),
            elementwise_backends: deepseek_v41_config::ELEMENTWISE_BACKENDS.to_vec(),
        },
        engram_prefetch: parallel
            .deepinfer
            .map_or(true, |engine| engine.engram_fetch)
            .then(|| DeepseekV41EngramPrefetchLocalWorkletConfig {
                tp_size: 1,
                engram_num_heads: model.engram_hash_heads,
                engram_head_dim: model.engram_head_dim,
                quant_block_size: 32,
                table_rows: ENGRAM_TABLE_ROWS_TP1,
                residency: "host_uva".into(),
                weight_dtype: DType::Fp8E4m3,
                gpu_name: gpu.clone(),
                backends: deepseek_v41_config::ENGRAM_LOOKUP_BACKENDS.to_vec(),
            }),
        layer0: dp_layer(layer0_kind, vec![0]),
        bodies,
        plan,
        head: DeepseekV41HeadTpWorkletConfig {
            tp_size: 1,
            hidden_size: model.hidden_size.into(),
            hc_mult: model.hc_mult,
            vocab_size: model.vocab_size,
            gpu_name: gpu,
            lm_head_backends: deepseek_v41_config::LM_HEAD_BACKENDS.to_vec(),
            all_gather_backends: deepseek_v41_config::ALL_GATHER_PROXY_BACKENDS.to_vec(),
            elementwise_backends: deepseek_v41_config::ELEMENTWISE_BACKENDS.to_vec(),
            mhc_post_backends: parallel
                .deepinfer
                .map(|_| DEEPINFER_MHC_UNFUSED_BACKENDS.to_vec()),
            lm_head_fp32_backends: parallel
                .deepinfer
                .map(|_| DEEPINFER_LM_HEAD_BACKENDS.to_vec()),
        },
        kv_cache_layout,
        replay,
        late_bodies,
        graphs,
    })
}

/// `max_rank_tokens`: the most rows one rank sends to the all-gatherv (its
/// token budget, or its largest graph when padded past it).
pub(crate) fn dp_layer_config(
    tp1: DeepseekV41LayerConfig,
    max_rank_tokens: u32,
) -> DeepseekV41DpLayerConfig {
    DeepseekV41DpLayerConfig {
        layers: tp1.layers,
        engram: tp1.engram,
        attention: tp1.attention,
        ffn: DeepseekV41MoeFfnDpEpWorkletConfig {
            ffn: tp1.ffn,
            collective_backends: COLLECTIVE_BACKENDS.to_vec(),
            max_rank_tokens,
        },
        mega: None,
    }
}

/// One GPU's layer under DeepInfer: its EP group is the GPU itself (the PP
/// arch's stages), so the mega MoE spans `ffn.ep_size` GPUs. The same
/// DeepInfer kinds as a DP rank's layer (`deepinfer_backends`).
pub(crate) fn deepinfer_layer(
    tp1: &mut DeepseekV41LayerConfig,
    model: &DeepseekV41ModelCfg,
    kind: &LayerKind,
    engine: &DeepInferEngine,
    max_gpu_tokens: u32,
) {
    deepinfer_backends(tp1, model, kind, max_gpu_tokens);
    let vllm = DeepseekV41MoeFfnDpEpWorkletConfig {
        ffn: tp1.ffn.clone(),
        collective_backends: Vec::new(),
        max_rank_tokens: max_gpu_tokens,
    };
    tp1.mega = Some(
        mega_ffn_config(&vllm, &tp1.layers, engine, max_gpu_tokens)
            .expect("the caller checked every layer's demand"),
    );
}

/// DeepInfer's kernels on a body layer: DeepGEMM MXFP8 for every MXFP8
/// projection the vLLM fork runs through FlashInfer, and DeepInfer's own
/// mHC, prefill indexer and prefill attention kinds.
pub(crate) fn deepinfer_backends(
    tp1: &mut DeepseekV41LayerConfig,
    model: &DeepseekV41ModelCfg,
    kind: &LayerKind,
    max_rank_tokens: u32,
) {
    tp1.attention.gemm_backends = DEEPINFER_GEMM_BACKENDS.to_vec();
    tp1.attention.prequantized_gemm_backends = DEEPINFER_GEMM_BACKENDS.to_vec();
    tp1.attention.wo_a_backends = DEEPINFER_WO_A_BACKENDS.to_vec();
    // Decode attention: the image's own FlashMLA build of
    // `fused_norm_rope_attn_rope_cast.decode`, called without top-k lengths
    // and never through swap-AB (capture: one `fwd_kernel` per layer).
    tp1.attention.mega_attn_backends = DEEPINFER_DECODE_ATTN_BACKENDS.to_vec();
    tp1.attention.swapab_attn_backends = Vec::new();
    tp1.attention.deepinfer = Some(DeepseekV41AttentionDeepInfer {
        mega_mhc_backends: DEEPINFER_MEGA_MHC_BACKENDS.to_vec(),
        mhc_unfused_backends: DEEPINFER_MHC_UNFUSED_BACKENDS.to_vec(),
        prefill_attn_backends: DEEPINFER_PREFILL_ATTN_BACKENDS.to_vec(),
        q_b_norm: DEEPINFER_Q_B_NORM,
        index_logits_backends: DEEPINFER_INDEX_LOGITS_BACKENDS.to_vec(),
        candidate_block_max_backends: DEEPINFER_CANDIDATE_BLOCK_MAX_BACKENDS.to_vec(),
        topk_backends: DEEPINFER_TOPK_BACKENDS.to_vec(),
        max_tokens_per_rank: max_rank_tokens,
        candidate_topk_blocks: model.candidate_topk_blocks,
        candidate_block_size: model.candidate_block_size,
        candidate_metadata: kind.candidate_metadata,
        paged_metadata: kind.paged_metadata,
        index_decode_logits_backends: DEEPINFER_INDEX_DECODE_LOGITS_BACKENDS.to_vec(),
        // The non-speculative step; the DSpark arch widens it to the verify width.
        decode_next_n: 1,
        kv_backends: DEEPINFER_KV_BACKENDS.to_vec(),
        memcpy_backends: DEEPINFER_MEMCPY_BACKENDS.to_vec(),
        block_size: DEEPINFER_BLOCK_SIZE,
        swa_ring_tokens: model.sliding_window + DEEPINFER_BACKTRACKING_TOKENS,
        // The first layer builds the step's `kv_swa_full_index`.
        builds_swa_index: tp1.layers == [0],
    });
    if let Some(engram) = &mut tp1.engram {
        engram.gemm_backends = DEEPINFER_GEMM_BACKENDS.to_vec();
        engram.engram_gate_backends = Some(DEEPINFER_ENGRAM_GATE_BACKENDS.to_vec());
        engram.mhc_unfused_backends = Some(DEEPINFER_MHC_UNFUSED_BACKENDS.to_vec());
        engram.attn_norm_backends = Some(DEEPINFER_KV_BACKENDS.to_vec());
    }
}

/// DeepInfer's FFN from the vLLM FFN's geometry: the mega MoE over the
/// logical experts plus the EPLB redundant slots.
pub(crate) fn mega_ffn_config(
    vllm: &DeepseekV41MoeFfnDpEpWorkletConfig,
    layers: &[u32],
    engine: &DeepInferEngine,
    max_rank_tokens: u32,
) -> std::result::Result<DeepseekV41MegaMoeFfnDpEpWorkletConfig, BuildError> {
    let f = &vllm.ffn;
    let intermediate = f.moe_intermediate_size.get();
    assert_eq!(
        f.shared_intermediate_size.get() % intermediate,
        0,
        "the shared expert must be whole experts of the routed width"
    );
    let demand = match engine.prefill_chunk_tokens {
        Some(chunk) => f.expert_demand.with_group_size(chunk),
        None => f.expert_demand.clone(),
    };
    Ok(DeepseekV41MegaMoeFfnDpEpWorkletConfig {
        ep_size: f.ep_size,
        hidden_size: f.hidden_size.clone(),
        hc_mult: f.hc_mult,
        num_logical_experts: f.num_experts.clone(),
        num_physical_experts: f.num_experts.get() + engine.num_redundant_experts,
        num_shared_experts: f.shared_intermediate_size.get() / intermediate,
        top_k: f.top_k,
        // The V4.1 config parser accepts only `sqrtsoftplus`.
        scoring_func: "sqrtsoftplus".to_string(),
        moe_intermediate_size: f.moe_intermediate_size.clone(),
        max_rank_tokens,
        gpu_name: f.gpu_name.clone(),
        mhc_backends: DEEPINFER_MEGA_MHC_BACKENDS.to_vec(),
        mega_gate_backends: DEEPINFER_MEGA_GATE_BACKENDS.to_vec(),
        mega_moe_backends: DEEPINFER_MEGA_MOE_BACKENDS.to_vec(),
        // Every layer routes and is placed from its own history.
        layer_demands: layers
            .iter()
            .map(|&layer| {
                demand
                    .layer(layer as usize)
                    .map_err(|err| fit_failed(format!("mega MoE demand: {err:#}")))
            })
            .collect::<std::result::Result<_, _>>()?,
        fold_demand: demand,
        placement: if engine.force_load_balance {
            SlotPlacement::ForcedBalance {
                num_redundant: engine.num_redundant_experts,
            }
        } else {
            // DeepInfer's EPLB over its redundant slots.
            SlotPlacement::Eplb {
                num_redundant: engine.num_redundant_experts,
            }
        },
    })
}

pub struct DeepseekV41DpLayerResolved {
    pub(crate) layers: Vec<u32>,
    /// DP ranks (the FFN's EP group).
    pub(crate) ranks: usize,
    pub(crate) engram: Option<DeepseekV41EngramTpWorkletResolved>,
    pub(crate) attention: DeepseekV41AttentionTpWorkletResolved,
    pub(crate) ffn: DpFfnResolved,
}

/// The FFN a body runs: vLLM's all-gather / fused MoE / reduce-scatter, or
/// DeepInfer's mega MoE.
pub(crate) enum DpFfnResolved {
    Vllm(DeepseekV41MoeFfnDpEpWorkletResolved),
    Mega(DeepseekV41MegaMoeFfnDpEpWorkletResolved),
}

pub(crate) enum DpFfn {
    Vllm(DeepseekV41MoeFfnDpEpWorklet),
    Mega(DeepseekV41MegaMoeFfnDpEpWorklet),
}

pub struct DeepseekV41VllmDpResolved {
    prologue: DeepseekV41PrologueTpWorkletResolved,
    engram_prefetch: Option<DeepseekV41EngramPrefetchLocalWorkletResolved>,
    layer0: DeepseekV41DpLayerResolved,
    bodies: Vec<DeepseekV41DpLayerResolved>,
    plan: Vec<PlanNode>,
    head: DeepseekV41HeadTpWorkletResolved,
    kv_cache_layout: KvCacheLayout,
    max_model_len: u32,
    replay: Option<DpReplayResolved>,
    late_bodies: Vec<bool>,
    graphs: DeepseekV41CudaGraphs,
}

pub struct DpReplayResolved {
    rule: BoundedReplay,
    cut_body: usize,
    write_kv: DeepseekV41AttentionTpWorkletResolved,
    gather: ElementwiseKernelConfig,
    scatter: ElementwiseKernelConfig,
}

pub(crate) fn resolve_layer(config: &DeepseekV41DpLayerConfig) -> DeepseekV41DpLayerResolved {
    DeepseekV41DpLayerResolved {
        layers: config.layers.clone(),
        ranks: config.ffn.ffn.ep_size as usize,
        engram: config
            .engram
            .as_ref()
            .map(DeepseekV41EngramTpWorklet::resolve_config),
        attention: DeepseekV41AttentionTpWorklet::resolve_config(&config.attention),
        ffn: match &config.mega {
            Some(mega) => {
                DpFfnResolved::Mega(DeepseekV41MegaMoeFfnDpEpWorklet::resolve_config(mega))
            }
            None => DpFfnResolved::Vllm(DeepseekV41MoeFfnDpEpWorklet::resolve_config(&config.ffn)),
        },
    }
}

pub fn resolve_configs(configs: &DeepseekV41VllmDpConfigs) -> DeepseekV41VllmDpResolved {
    DeepseekV41VllmDpResolved {
        prologue: DeepseekV41PrologueTpWorklet::resolve_config(&configs.prologue),
        engram_prefetch: configs
            .engram_prefetch
            .as_ref()
            .map(DeepseekV41EngramPrefetchLocalWorklet::resolve_config),
        layer0: resolve_layer(&configs.layer0),
        bodies: configs.bodies.iter().map(resolve_layer).collect(),
        plan: configs.plan.clone(),
        head: DeepseekV41HeadTpWorklet::resolve_config(&configs.head),
        kv_cache_layout: configs.kv_cache_layout.clone(),
        max_model_len: configs.layer0.attention.max_model_len,
        replay: configs.replay.as_ref().map(|replay| DpReplayResolved {
            rule: replay.rule,
            cut_body: replay.cut_body,
            write_kv: DeepseekV41AttentionTpWorklet::resolve_config(&replay.write_kv),
            gather: replay.gather.clone(),
            scatter: replay.scatter.clone(),
        }),
        late_bodies: configs.late_bodies.clone(),
        graphs: configs.graphs.clone(),
    }
}

/// One built body layer: optional Engram block, TP1 attention, DP MoE FFN.
pub(crate) struct DpLayerBody {
    name: String,
    layers: Vec<u32>,
    ranks: usize,
    engram: Option<DeepseekV41EngramTpWorklet>,
    attention: DeepseekV41AttentionTpWorklet,
    ffn: DpFfn,
}

impl DpLayerBody {
    pub(crate) fn build(
        model_name: &str,
        resolved: DeepseekV41DpLayerResolved,
        bridge: &PerfApiBridge,
    ) -> std::result::Result<Self, BuildError> {
        let name = format!("{model_name}.layer{}", resolved.layers[0]);
        Ok(Self {
            engram: match resolved.engram {
                Some(engram) => Some(DeepseekV41EngramTpWorklet::build(
                    format!("{name}.engram"),
                    engram,
                    bridge,
                )?),
                None => None,
            },
            attention: DeepseekV41AttentionTpWorklet::build(
                format!("{name}.attn"),
                resolved.attention,
                bridge,
            )?,
            ffn: match resolved.ffn {
                DpFfnResolved::Vllm(ffn) => DpFfn::Vllm(DeepseekV41MoeFfnDpEpWorklet::build(
                    format!("{name}.ffn"),
                    ffn,
                    bridge,
                )?),
                DpFfnResolved::Mega(ffn) => DpFfn::Mega(DeepseekV41MegaMoeFfnDpEpWorklet::build(
                    format!("{name}.ffn"),
                    ffn,
                    bridge,
                )?),
            },
            layers: resolved.layers,
            ranks: resolved.ranks,
            name,
        })
    }

    /// One rank's segment before the dispatch.
    fn compile_rank(&self, b: &mut CostTreeBuilder) -> Vec<CostNode> {
        let mut leaves = Vec::new();
        if let Some(engram) = &self.engram {
            leaves.push(engram.compile(b));
        }
        leaves.push(self.attention.compile(b));
        leaves.extend(match &self.ffn {
            DpFfn::Vllm(ffn) => ffn.compile_local(b),
            DpFfn::Mega(ffn) => ffn.compile_local(b),
        });
        leaves
    }

    /// The exchange and every rank's post-combine add.
    fn compile_tail(&self, b: &mut CostTreeBuilder) -> Vec<CostNode> {
        let ranks = self.ranks;
        match &self.ffn {
            DpFfn::Vllm(ffn) => vec![
                ffn.compile_exchange(ranks, b),
                labeled_max(
                    format!("{}.ffn.residual_add [Max over DP ranks]", self.name),
                    (0..ranks).map(|_| ffn.compile_post(b)).collect(),
                ),
            ],
            // The mega MoE writes routed + shared; the next mHC takes the residual.
            DpFfn::Mega(ffn) => vec![ffn.compile_exchange(b)],
        }
    }

    /// The whole layer; at the replay cut each rank's segment opens with the
    /// boundary's `write_kv` and gather.
    pub(crate) fn compile(
        &self,
        boundary: Option<&DpReplayBoundary>,
        b: &mut CostTreeBuilder,
    ) -> CostNode {
        let ranks = (0..self.ranks)
            .map(|_| {
                let mut leaves = Vec::new();
                if let Some(boundary) = boundary {
                    leaves.push(boundary.write_kv.compile(b));
                    leaves.push(boundary.gather.compile(b));
                }
                leaves.extend(self.compile_rank(b));
                CostNode::Sum(leaves)
            })
            .collect();
        let mut children = vec![labeled_max(
            format!(
                "{} [Max over DP ranks: {}Engram? -> attention -> FFN up to the dispatch]",
                self.name,
                if boundary.is_some() {
                    "replay write_kv -> gather -> "
                } else {
                    ""
                },
            ),
            ranks,
        )];
        children.extend(self.compile_tail(b));
        CostNode::Labeled {
            label: format!("{} [layers {:?}]", self.name, self.layers),
            child: Box::new(CostNode::Sum(children)),
        }
    }

    fn eval_rank(&self, rank: &LayerInput, ev: &mut Evaluator) {
        if let Some(engram) = &self.engram {
            engram.eval(
                &DeepseekV41EngramTpWorkletInput {
                    num_tokens: rank.rows,
                },
                ev,
            );
        }
        self.attention.eval(&rank.attention, ev);
        match &self.ffn {
            DpFfn::Vllm(ffn) => ffn.eval_local(&ffn_rank_input(rank), ev),
            DpFfn::Mega(ffn) => ffn.eval_local(&ffn_rank_input(rank), ev),
        }
    }

    fn eval_tail(&self, input: &DpLayerInput, ev: &mut Evaluator) {
        match &self.ffn {
            DpFfn::Vllm(ffn) => {
                ffn.eval_exchange(&input.exchange, ev);
                for rank in &input.exchange.ranks {
                    ffn.eval_post(rank, ev);
                }
            }
            DpFfn::Mega(ffn) => ffn.eval_exchange(&input.exchange, ev),
        }
    }

    /// `input` is the batch this body runs (the replay batch for a late
    /// body); `boundary` is set on the cut body.
    ///
    /// `idle`: no rank runs a row of this body (a deferred back pass with an
    /// empty stash); `input` is then a placeholder walked to keep the slot
    /// order and the body costs nothing, while the cut boundary's `write_kv`
    /// still runs.
    pub(crate) fn eval(
        &self,
        input: &DpLayerInput,
        boundary: Option<(&DpReplayBoundary, &DpStep)>,
        idle: bool,
        ev: &mut Evaluator,
    ) {
        for (rank, layer) in input.ranks.iter().enumerate() {
            let mut written;
            let mut layer = layer;
            if let Some((boundary, step)) = boundary {
                boundary.eval_rank(step, rank, ev);
                if step.replay.is_some() {
                    // The cut's `write_kv` stored this layer's main and index KV.
                    written = layer.clone();
                    written.attention.kv_written = true;
                    layer = &written;
                }
            }
            let start = ev.filled();
            self.eval_rank(layer, ev);
            if idle {
                ev.zero_from(start);
            }
        }
        let start = ev.filled();
        self.eval_tail(input, ev);
        if idle {
            ev.zero_from(start);
        }
    }
}

pub(crate) fn labeled_max(label: String, children: Vec<CostNode>) -> CostNode {
    CostNode::Labeled {
        label,
        child: Box::new(CostNode::Max {
            overlap: 1.0,
            children,
        }),
    }
}

/// The built bounded-replay boundary, run by every rank on its own rows.
pub(crate) struct DpReplayBoundary {
    cut_body: usize,
    write_kv: DeepseekV41AttentionTpWorklet,
    gather: Op<ElementwiseKernel>,
    scatter: Op<ElementwiseKernel>,
}

impl DpReplayBoundary {
    /// The cut layer's `write_kv` over the rank's whole batch and the gather
    /// of its replay rows; both zero on a step that does not replay.
    fn eval_rank(&self, step: &DpStep, rank: usize, ev: &mut Evaluator) {
        let write_kv = match &step.replay {
            Some(_) => DeepseekV41AttentionTpWorkletInput {
                write_kv_only: true,
                ..step.full.ranks[rank].attention.clone()
            },
            None => DeepseekV41AttentionTpWorkletInput {
                num_tokens: 0,
                prefill_query_context_pairs: Vec::new(),
                decode_kv_lens: Vec::new(),
                aux_stream_live: false,
                full_graph: false,
                mhc_overlap: false,
                write_kv_only: true,
                kv_written: false,
            },
        };
        self.write_kv.eval(&write_kv, ev);
        let gathered = step.replay.as_ref().map_or(0, |late| late.ranks[rank].rows);
        eval_or_zero(
            &self.gather,
            ElementwiseKernelInput {
                num_tokens: gathered,
            },
            gathered == 0,
            ev,
        );
    }
}

pub struct DeepseekV41VllmDpModel {
    name: String,
    prologue: DeepseekV41PrologueTpWorklet,
    engram_prefetch: Option<DeepseekV41EngramPrefetchLocalWorklet>,
    layer0: DpLayerBody,
    bodies: Vec<DpLayerBody>,
    plan: Vec<PlanNode>,
    head: DeepseekV41HeadTpWorklet,
    max_model_len: u32,
    kv_cache_layout: KvCacheLayout,
    replay_rule: Option<BoundedReplay>,
    replay: Option<DpReplayBoundary>,
    late_bodies: Vec<bool>,
    graphs: DeepseekV41CudaGraphs,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
}

pub fn build(
    name: String,
    resolved: DeepseekV41VllmDpResolved,
    bridge: &PerfApiBridge,
) -> std::result::Result<DeepseekV41VllmDpModel, BuildError> {
    let bodies = resolved
        .bodies
        .into_iter()
        .map(|body| DpLayerBody::build(&name, body, bridge))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let replay_rule = resolved.replay.as_ref().map(|replay| replay.rule);
    let replay = match resolved.replay {
        Some(replay) => {
            let cut = format!("{name}.layer{}", replay.rule.cut_layer);
            let elementwise = |leaf: String, config| -> std::result::Result<_, BuildError> {
                Ok(Op::new(
                    leaf.clone(),
                    Arc::new(ElementwiseKernel::build(leaf, config, bridge)?),
                ))
            };
            Some(DpReplayBoundary {
                cut_body: replay.cut_body,
                write_kv: DeepseekV41AttentionTpWorklet::build(
                    format!("{cut}.write_kv"),
                    replay.write_kv,
                    bridge,
                )?,
                gather: elementwise(format!("{name}.replay.gather"), replay.gather)?,
                scatter: elementwise(format!("{name}.replay.scatter"), replay.scatter)?,
            })
        }
        None => None,
    };
    let mut model = DeepseekV41VllmDpModel {
        prologue: DeepseekV41PrologueTpWorklet::build(
            format!("{name}.prologue"),
            resolved.prologue,
            bridge,
        )?,
        engram_prefetch: match resolved.engram_prefetch {
            Some(prefetch) => Some(DeepseekV41EngramPrefetchLocalWorklet::build(
                format!("{name}.engram_prefetch"),
                prefetch,
                bridge,
            )?),
            None => None,
        },
        layer0: DpLayerBody::build(&name, resolved.layer0, bridge)?,
        bodies,
        plan: resolved.plan,
        head: DeepseekV41HeadTpWorklet::build(format!("{name}.head"), resolved.head, bridge)?,
        max_model_len: resolved.max_model_len,
        kv_cache_layout: resolved.kv_cache_layout,
        replay_rule,
        replay,
        late_bodies: resolved.late_bodies,
        graphs: resolved.graphs,
        cost_flat: Vec::new(),
        n_slots: 0,
        name,
    };
    let tree = model.cost_tree();
    model.cost_flat = tree.flatten();
    model.n_slots = tree.n_slots();
    Ok(model)
}

impl DeepseekV41VllmDpModel {
    pub fn cost_tree(&self) -> CostTree {
        let mut b = CostTreeBuilder::new();
        let sections = self.compile_sections(&mut b);
        let root = CostNode::Labeled {
            label: format!(
                "{} (DeepseekV41VllmDpModel) [DP{dp} attention at TP1, EP{dp} experts \
                 behind MXFP8 all_gatherv / bf16 reduce_scatterv; {} unique bodies over 40 \
                 layers; bounded_replay={}]",
                self.name,
                self.bodies.len() + 1,
                self.replay.is_some(),
                dp = self.layer0.ranks,
            ),
            child: Box::new(CostNode::Sum(sections)),
        };
        b.finish(root)
    }

    /// The target forward, prologue to head, in evaluation order
    /// ([`Self::eval_step`]); a wrapper (the DSpark drafter) sums these with
    /// its own sections.
    pub(crate) fn compile_sections(&self, b: &mut CostTreeBuilder) -> Vec<CostNode> {
        // Layer 0's rank segment opens with the prologue and closes with the
        // two Engram lookups, which contend with it on the same device
        // (`compile_joined`) and finish before the first dispatch.
        let layer0_ranks = (0..self.layer0.ranks)
            .map(|_| {
                let mut main = vec![self.prologue.compile(b)];
                main.extend(self.layer0.compile_rank(b));
                match &self.engram_prefetch {
                    Some(prefetch) => prefetch.compile_joined(b, CostNode::Sum(main)),
                    None => CostNode::Sum(main),
                }
            })
            .collect();
        let mut layer0 = vec![labeled_max(
            format!(
                "{} [Max over DP ranks: prologue -> layer-0 attention -> FFN up to the \
                 dispatch, Engram lookups]",
                self.layer0.name
            ),
            layer0_ranks,
        )];
        layer0.extend(self.layer0.compile_tail(b));
        let mut sections = vec![CostNode::Labeled {
            label: format!("{} [layers [0]]", self.layer0.name),
            child: Box::new(CostNode::Sum(layer0)),
        }];
        sections.extend(self.compile_plan(&self.plan, b));
        let heads = (0..self.layer0.ranks)
            .map(|_| {
                let mut leaves = Vec::new();
                if let Some(replay) = &self.replay {
                    leaves.push(replay.scatter.compile(b));
                }
                leaves.push(self.head.compile(b));
                CostNode::Sum(leaves)
            })
            .collect();
        sections.push(labeled_max(
            format!(
                "{}.head [Max over DP ranks: {}head, full vocabulary]",
                self.name,
                if self.replay.is_some() {
                    "replay scatter -> "
                } else {
                    ""
                }
            ),
            heads,
        ));
        sections
    }

    pub fn max_model_len(&self) -> u32 {
        self.max_model_len
    }

    pub fn replay_rule(&self) -> Option<&BoundedReplay> {
        self.replay_rule.as_ref()
    }

    /// Each rank's captured graphs (decode query length 1); a speculative
    /// wrapper builds its own for its verify width.
    pub fn graphs(&self) -> &DeepseekV41CudaGraphs {
        &self.graphs
    }

    fn boundary_at(&self, index: usize) -> Option<&DpReplayBoundary> {
        self.replay.as_ref().filter(|r| r.cut_body == index)
    }

    fn compile_plan(&self, plan: &[PlanNode], b: &mut CostTreeBuilder) -> Vec<CostNode> {
        plan.iter()
            .map(|node| match node {
                PlanNode::Body(index) => self.bodies[*index].compile(self.boundary_at(*index), b),
                PlanNode::Repeat { n, body } => {
                    let children = self.compile_plan(body, b);
                    CostNode::Scale {
                        n: *n,
                        child: Box::new(if children.len() == 1 {
                            children.into_iter().next().unwrap()
                        } else {
                            CostNode::Sum(children)
                        }),
                    }
                }
            })
            .collect()
    }

    fn eval_plan(&self, plan: &[PlanNode], step: &DpStep, ev: &mut Evaluator) {
        for node in plan {
            match node {
                PlanNode::Body(index) => {
                    let (input, idle) = match &step.replay {
                        Some(late) if self.late_bodies[*index] => match late.idle() {
                            true => (&step.full, true),
                            false => (late, false),
                        },
                        _ => (&step.full, false),
                    };
                    let boundary = self.boundary_at(*index).map(|boundary| (boundary, step));
                    self.bodies[*index].eval(input, boundary, idle, ev)
                }
                PlanNode::Repeat { body, .. } => self.eval_plan(body, step, ev),
            }
        }
    }

    pub(crate) fn eval_step(&self, step: &DpStep, ev: &mut Evaluator) {
        for rank in &step.full.ranks {
            let tokens = rank.rows;
            self.prologue.eval(
                &DeepseekV41PrologueTpWorkletInput { num_tokens: tokens },
                ev,
            );
            self.layer0.eval_rank(rank, ev);
            if let Some(prefetch) = &self.engram_prefetch {
                prefetch.eval(
                    &DeepseekV41EngramPrefetchLocalWorkletInput { num_tokens: tokens },
                    ev,
                );
            }
        }
        self.layer0.eval_tail(&step.full, ev);
        self.eval_plan(&self.plan, step, ev);
        for (index, rank) in step.full.ranks.iter().enumerate() {
            let late_rows = step.replay.as_ref().map(|late| late.ranks[index].rows);
            if let Some(replay) = &self.replay {
                let scattered = match late_rows {
                    Some(_) if !step.deferred => rank.rows,
                    _ => 0,
                };
                eval_or_zero(
                    &replay.scatter,
                    ElementwiseKernelInput {
                        num_tokens: scattered,
                    },
                    scattered == 0,
                    ev,
                );
            }
            self.head.eval(
                &DeepseekV41HeadTpWorkletInput {
                    num_tokens: match late_rows {
                        Some(late) if step.deferred => late,
                        _ => rank.rows,
                    },
                    mhc_post_rows: late_rows.unwrap_or(rank.rows),
                    logits_rows: step.logits_rows[index],
                },
                ev,
            );
        }
    }

    fn normalize(&self, batch: &UnifiedArchInput) -> std::result::Result<DpStep, String> {
        normalize_ranks(
            &self.graphs,
            batch,
            self.layer0.ranks,
            self.max_model_len,
            self.replay_rule.as_ref(),
        )
    }

    fn eval_checked(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        let step = self
            .normalize(batch)
            .unwrap_or_else(|reason| panic!("invalid DeepSeek-V4.1 DP4 input: {reason}"));
        slots.clear();
        slots.resize(self.n_slots, LeafMetrics::ZERO);
        let mut evaluator = match inputs {
            Some(inputs) => Evaluator::with_inputs(slots, inputs),
            None => Evaluator::new(slots),
        };
        self.eval_step(&step, &mut evaluator);
        assert_eq!(
            evaluator.filled(),
            self.n_slots,
            "eval must fill every compiled slot"
        );
        drop(evaluator);
        CostTree::aggregate(&self.cost_flat, slots, scratch)
    }
}

impl IterwiseUnifiedModel for DeepseekV41VllmDpModel {
    fn back_pass_window(&self) -> Option<u32> {
        self.replay_rule.map(|rule| rule.window)
    }

    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.normalize(batch).map(|_| ())
    }

    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        self.eval_checked(batch, slots, scratch, None)
    }

    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        self.eval_checked(batch, slots, scratch, Some(inputs))
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.cost_tree().manifest()
    }

    /// One DP rank's cache for the requests it owns: the TP arch's packed
    /// groups at TP1 (nothing replicated).
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn gpus_per_replica(&self) -> u16 {
        self.layer0.ranks as u16
    }

    /// One KV partition and one scheduler per engine core.
    fn num_attn_dp_groups(&self) -> u16 {
        self.layer0.ranks as u16
    }

    /// Each partition is one GPU's cache.
    fn num_attn_shards(&self) -> u16 {
        1
    }
}

/// A no-spec DP batch: one group per rank.
#[cfg(test)]
fn normalize_input(
    graphs: &DeepseekV41CudaGraphs,
    input: &UnifiedArchInput,
    max_model_len: u32,
    replay: Option<&BoundedReplay>,
) -> std::result::Result<DpStep, String> {
    normalize_ranks(graphs, input, DP_SIZE as usize, max_model_len, replay)
}

/// Build from the checkpoint config (used by `arch::build`).
pub fn model_cfg(spec: &ModelSpec) -> Result<DeepseekV41ModelCfg> {
    DeepseekV41ModelCfg::from_json(Path::new(&spec.model_config), spec)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::ArchGroupInput;
    use crate::unison::model::deepseek_v41::config::{DeepseekV41Step, GraphMode};
    use crate::contract::kv_layout::{ModelRole, PartStorage};
    use crate::unison::model::deepseek_v41::data_parallel::{
        deepinfer_kv_cache_layout, normalize_dp_steps,
    };
    use crate::unison::model::deepseek_v41::config as deepseek_v41_config;

    const GPU_NAME: &str = "NVIDIA B200";
    const CONFIG: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/model/config/deepseek_v41_flash.json"
    );

    fn cfg() -> DeepseekV41ModelCfg {
        model_cfg(&ModelSpec {
            model_config: CONFIG.into(),
            num_layers: None,
            sim_num_layers: None,
            fp8: true,
            unison: false,
        })
        .unwrap()
    }

    fn parallel() -> DeepseekV41VllmDpParallel {
        DeepseekV41VllmDpParallel {
            gpu_name: GPU_NAME.into(),
            max_model_len: 131_072,
            decoder_swa_bounded_replay: true,
            max_num_batched_tokens: 2048,
            cudagraph_capture_sizes: deepseek_v41_config::vllm_default_cudagraph_capture_sizes(2048),
            deepinfer: None,
            dp_size: DP_SIZE,
        }
    }

    fn graphs() -> DeepseekV41CudaGraphs {
        let p = parallel();
        DeepseekV41CudaGraphs::new(&p.cudagraph_capture_sizes, deepseek_v41_config::MAX_NUM_SEQS, &[1])
    }

    fn uniform_demand() -> ExpertDemand {
        ExpertDemand::Popularity {
            layerwise_global_ppm: vec![vec![1_000_000 / 384; 384]; 40],
        }
    }

    fn built() -> DeepseekV41VllmDpModel {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let configs = build_configs(&cfg(), &parallel(), &uniform_demand()).unwrap();
        build("dp".into(), resolve_configs(&configs), &bridge).unwrap()
    }

    fn group(prefill: &[(u32, u32)], decode: &[u32]) -> ArchGroupInput {
        let prefill_tokens: u32 = prefill.iter().map(|&(_, append)| append).sum();
        ArchGroupInput {
            prefill_chunk_pairs: prefill.to_vec(),
            decode_kv_lens: decode.to_vec(),
            prefill_tokens,
            decode_tokens: decode.len() as u32,
            batch_tokens: prefill_tokens + decode.len() as u32,
            ..Default::default()
        }
    }

    fn input(groups: Vec<ArchGroupInput>) -> UnifiedArchInput {
        UnifiedArchInput {
            groups,
            ..Default::default()
        }
    }

    #[test]
    fn configs_run_every_dense_part_at_tp1_and_split_only_the_experts() {
        let configs = build_configs(&cfg(), &parallel(), &uniform_demand()).unwrap();
        assert_eq!(configs.bodies.len(), 9);
        let resolved = resolve_configs(&configs);
        for body in resolved.bodies.iter().chain([&resolved.layer0]) {
            assert_eq!(body.attention.raw_cfg.tp_size, 1);
            let DpFfnResolved::Vllm(ffn) = &body.ffn else {
                panic!("the vLLM engine runs the vLLM FFN")
            };
            assert_eq!(ffn.ffn.fused_moe.num_local_experts.get(), 96);
            assert!(ffn.ffn.all_reduce.is_none());
            assert_eq!(ffn.dispatch.num_gpus, 4);
        }
        assert_eq!(resolved.head.lm_head.n.get(), 129_280);
        assert!(resolved.head.logits_all_gather.is_none());
        assert!(resolved.prologue.embedding_all_reduce.is_none());
        assert_eq!(
            resolved
                .engram_prefetch
                .as_ref()
                .unwrap()
                .lookup
                .local_heads,
            24
        );
        let engram = resolved.bodies[0].engram.as_ref().unwrap();
        assert!(engram.all_gather.is_none());
    }

    #[test]
    fn deepinfer_swaps_the_ffn_linears_and_replay_window_only() {
        let mut p = parallel();
        p.deepinfer = Some(DeepInferEngine {
            num_redundant_experts: 32,
            yoco_keep_tokens: Some(140),
            engram_fetch: false,
            force_load_balance: false,
            prefill_chunk_tokens: None,
            max_num_seqs: 256,
        });
        let configs = build_configs(&cfg(), &p, &uniform_demand()).unwrap();
        assert!(configs.engram_prefetch.is_none());
        assert_eq!(configs.replay.as_ref().unwrap().rule.window, 140);
        for body in configs.bodies.iter().chain([&configs.layer0]) {
            let mega = body.mega.as_ref().unwrap();
            assert_eq!(
                (mega.num_physical_experts, mega.num_shared_experts),
                (416, 1)
            );
            assert_eq!(mega.num_logical_experts.get(), 384);
            assert_eq!(body.attention.gemm_backends, DEEPINFER_GEMM_BACKENDS);
            assert_eq!(
                body.attention.mega_attn_backends,
                DEEPINFER_DECODE_ATTN_BACKENDS
            );
            assert!(body.attention.swapab_attn_backends.is_empty());
        }
        // 384 + 30 slots do not split over 4 ranks.
        p.deepinfer = Some(DeepInferEngine {
            num_redundant_experts: 30,
            yoco_keep_tokens: Some(140),
            engram_fetch: true,
            force_load_balance: false,
            prefill_chunk_tokens: None,
            max_num_seqs: 256,
        });
        assert!(build_configs(&cfg(), &p, &uniform_demand()).is_err());
    }

    /// Catches the sparse candidate schedule priced on every consumer (they
    /// share one folded body unless the first one is its own kind), DeepInfer
    /// slots leaking into the vLLM engine, or an overlap boundary under
    /// DeepInfer.
    #[test]
    fn deepinfer_builds_the_candidate_schedule_on_the_first_consumer_only() {
        let mut p = parallel();
        let vllm = build_configs(&cfg(), &p, &uniform_demand()).unwrap();
        for body in vllm.bodies.iter().chain([&vllm.layer0]) {
            assert!(body.attention.deepinfer.is_none());
            assert!(body
                .engram
                .as_ref()
                .map_or(true, |e| e.mhc_unfused_backends.is_none()));
        }
        assert!(vllm.head.mhc_post_backends.is_none());
        p.deepinfer = Some(DeepInferEngine {
            num_redundant_experts: 32,
            yoco_keep_tokens: Some(140),
            engram_fetch: false,
            force_load_balance: true,
            prefill_chunk_tokens: None,
            max_num_seqs: 256,
        });
        let configs = build_configs(&cfg(), &p, &uniform_demand()).unwrap();
        let metadata: Vec<Vec<u32>> = configs
            .bodies
            .iter()
            .filter(|body| {
                body.attention
                    .deepinfer
                    .as_ref()
                    .unwrap()
                    .candidate_metadata
            })
            .map(|body| body.layers.clone())
            .collect();
        assert_eq!(metadata, [vec![24]]);
        // `kv_swa_full_index` is built by layer 0 and again at the YOCO cut.
        let swa_index: Vec<Vec<u32>> = configs
            .bodies
            .iter()
            .chain([&configs.layer0])
            .filter(|body| body.attention.deepinfer.as_ref().unwrap().builds_swa_index)
            .map(|body| body.layers.clone())
            .collect();
        assert_eq!(swa_index, [vec![20], vec![0]]);
        assert_eq!(
            configs
                .layer0
                .attention
                .deepinfer
                .as_ref()
                .unwrap()
                .swa_ring_tokens,
            134
        );
        let consumers: Vec<u32> = configs
            .bodies
            .iter()
            .filter(|body| {
                body.attention.layer.candidate
                    == crate::unison::op::compound::deepseek_v41_indexer::DeepseekV41CandidateRole::Consumer
            })
            .flat_map(|body| body.layers.clone())
            .collect();
        assert_eq!(consumers, [24, 28, 32, 36]);
        let layer2 = configs
            .bodies
            .iter()
            .find(|body| body.layers[0] == 2)
            .unwrap();
        let resolved = resolve_layer(layer2);
        assert!(
            resolved.attention.mhc_overlap.is_none() && resolved.attention.entry_fused.is_none()
        );
        assert!(resolved.attention.entry_mega_mhc.is_some());
    }

    #[test]
    fn kv_layout_is_one_rank_of_the_tp_layout() {
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let configs = build_configs(&cfg(), &parallel(), &uniform_demand()).unwrap();
        let stride = 152_064;
        // Nothing replicated: one rank's packed block and null block.
        assert_eq!(configs.kv_cache_layout.engine.fixed_device_bytes, stride);
        // DP4/EP4 + DSpark capture (fork 5629b26146, 1017 checkpoint): rank 0
        // fit 493,892 blocks and logged "GPU KV cache size: 35,510,374 tokens,
        // Maximum concurrency for 131,072 tokens per request: 270.92x".
        let dspark = deepseek_v41_config::kv_cache_layout(&cfg(), 1, 3);
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * 2048),
            ..Default::default()
        };
        let accounting = KvAccounting::resolve(&dspark, options, 493_892 * stride).unwrap();
        let concurrency = accounting.concurrency_at(131_072);
        assert!(
            (concurrency / 270.92 - 1.0).abs() < 0.005,
            "{concurrency} vs 270.92"
        );
    }

    #[test]
    fn idle_ranks_join_with_a_dummy_token_and_graph_steps_pad_to_the_busiest() {
        // Decode-only: ranks of 12, 5, 0 and 1 requests pad to graph 16.
        let step = normalize_input(
            &graphs(),
            &input(vec![
                group(&[], &[100; 12]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            None,
        )
        .unwrap();
        assert_eq!(step.mode, GraphMode::Full);
        assert!(step.full.ranks.iter().all(|rank| rank.rows == 16));
        assert_eq!(step.full.exchange.collective_tokens, vec![16; 4]);
        assert_eq!(step.logits_rows, vec![12, 5, 0, 1]);
        assert_eq!(step.full.ranks[2].attention.decode_kv_lens, vec![1]);
        // FULL graph at 16 rows: aux stream and mHC overlap on every rank.
        assert!(step.full.ranks.iter().all(|r| r.attention.aux_stream_live));
        assert!(step.full.exchange.ranks.iter().all(|r| r.mhc_overlap));
        // 17 requests on one rank: FULL graph 24 (no overlap above 16 rows).
        let wide = normalize_input(
            &graphs(),
            &input(vec![
                group(&[], &[100; 17]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            None,
        )
        .unwrap();
        assert_eq!(wide.mode, GraphMode::Full);
        assert!(wide.full.ranks.iter().all(|rank| rank.rows == 24));
        assert!(wide.full.exchange.ranks.iter().all(|r| !r.mhc_overlap));

        // One prefill rank makes the step PIECEWISE: no aux stream, no overlap.
        let mixed = normalize_input(
            &graphs(),
            &input(vec![
                group(&[(0, 1000)], &[100; 3]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            None,
        )
        .unwrap();
        assert_eq!(mixed.mode, GraphMode::Piecewise);
        assert!(mixed.full.ranks.iter().all(|r| r.rows == 1008));
        assert!(mixed
            .full
            .ranks
            .iter()
            .all(|r| !r.attention.aux_stream_live));
        assert!(mixed.full.exchange.ranks.iter().all(|r| !r.mhc_overlap));
        assert!(mixed.replay.is_none());
    }

    #[test]
    fn ranks_replay_together_padded_to_the_busiest_replay_graph() {
        let rule = BoundedReplay::from_model(&cfg()).unwrap();
        // One 1000-row prefill pads every rank to PIECEWISE 1008 >= 768, so
        // the step replays: rank 0 keeps 128 + 3 rows, the others their decode
        // rows (the dummy its one row at q = 1); all pad to the 256-row replay graph.
        let step = normalize_input(
            &graphs(),
            &input(vec![
                group(&[(0, 1000)], &[100; 3]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            Some(&rule),
        )
        .unwrap();
        let late = step.replay.as_ref().unwrap();
        assert!(late.ranks.iter().all(|rank| rank.rows == 256));
        assert_eq!(late.exchange.collective_tokens, vec![256; 4]);
        assert_eq!(
            late.ranks[0].attention.prefill_query_context_pairs,
            vec![(128, 1000)]
        );
        assert_eq!(late.ranks[2].attention.decode_kv_lens, vec![1]);
        // A small PIECEWISE step does not replay on any rank.
        let small = normalize_input(
            &graphs(),
            &input(vec![
                group(&[(0, 500)], &[100; 3]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            Some(&rule),
        )
        .unwrap();
        assert!(small.replay.is_none());
        // Eager: only rank 0 has a > 128-row prefill, yet every rank replays.
        let eager = normalize_input(
            &graphs(),
            &input(vec![
                group(&[(0, 2100)], &[]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            Some(&rule),
        )
        .unwrap();
        assert_eq!(eager.mode, GraphMode::Eager);
        assert_eq!(eager.full.exchange.collective_tokens, vec![2100, 5, 1, 1]);
        assert_eq!(
            eager.replay.unwrap().exchange.collective_tokens,
            vec![128; 4]
        );
    }

    #[test]
    fn no_captured_graphs_run_every_rank_eager() {
        let eager = DeepseekV41CudaGraphs::new(&[], deepseek_v41_config::MAX_NUM_SEQS, &[1]);
        let step = normalize_input(
            &eager,
            &input(vec![
                group(&[], &[100; 12]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[300]),
            ]),
            131_072,
            None,
        )
        .unwrap();
        assert_eq!(step.mode, GraphMode::Eager);
        assert_eq!(step.full.exchange.collective_tokens, vec![12, 5, 1, 1]);
        let mut parallel = parallel();
        parallel.cudagraph_capture_sizes = Vec::new();
        let configs = build_configs(&cfg(), &parallel, &uniform_demand()).unwrap();
        assert_eq!(configs.graphs.max_tokens(), 0);
    }

    #[test]
    fn a_spec_dummy_is_one_uniform_request_and_keeps_the_full_graph() {
        let spec = DeepseekV41CudaGraphs::new(
            &deepseek_v41_config::vllm_default_cudagraph_capture_sizes(2048),
            deepseek_v41_config::MAX_NUM_SEQS,
            &[6],
        );
        let busy = DeepseekV41Step {
            prefill: Vec::new(),
            decode: vec![(6, 1000); 5],
        };
        let idle = DeepseekV41Step::default();
        let step = normalize_dp_steps(
            &spec,
            &[busy.clone(), busy.clone(), idle, busy],
            6,
            vec![30, 30, 0, 30],
            None,
        );
        assert_eq!(step.mode, GraphMode::Full);
        let padded = spec.full_decode_requests(5, 6).unwrap() * 6;
        assert!(step.full.ranks.iter().all(|rank| rank.rows == padded));
        assert_eq!(
            step.full.ranks[2].attention.decode_kv_lens,
            vec![1, 2, 3, 4, 5, 6]
        );
    }

    #[test]
    fn invalid_inputs_are_refused() {
        assert!(normalize_input(&graphs(), &input(vec![group(&[], &[1])]), 131_072, None).is_err());
        let idle = vec![group(&[], &[]); 4];
        assert!(normalize_input(&graphs(), &input(idle), 131_072, None).is_err());
        let too_long = vec![
            group(&[(131_000, 1000)], &[]),
            group(&[], &[1]),
            group(&[], &[1]),
            group(&[], &[1]),
        ];
        assert!(normalize_input(&graphs(), &input(too_long), 131_072, None).is_err());
    }

    #[test]
    fn segments_are_max_over_ranks_between_the_collectives() {
        let model = built();
        let tree = model.cost_tree();
        let manifest = tree.manifest();
        let names: Vec<&str> = manifest.slots.iter().map(|s| s.name.as_str()).collect();
        let count = |suffix: &str| names.iter().filter(|n| n.ends_with(suffix)).count();
        // One dispatch, experts and combine per unique layer body (10).
        assert_eq!(count(".routed.dispatch_all_gather"), 10);
        assert_eq!(count(".routed.combine_reduce_scatter"), 10);
        assert_eq!(count(".routed.fused_moe"), 10);
        // Every rank-local leaf appears once per rank.
        assert_eq!(count(".routed.router_gate"), 40);
        assert_eq!(count(".lm_head"), 4);
        assert_eq!(count(".engram_hash"), 4);
        // The replay boundary runs on every rank.
        assert_eq!(count(".layer20.write_kv.kv_insert"), 0);
        assert_eq!(count(".replay.gather"), 4);
        assert_eq!(count(".replay.scatter"), 4);
        // No TP all-reduce or logits gather anywhere.
        assert!(!names
            .iter()
            .any(|n| n.contains("all_reduce") || n.contains("logits_all_gather")));
    }

    #[test]
    fn mixed_and_decode_steps_pass_the_input_check() {
        // Kernel evaluation needs profile.db rows (timing-predict covers it);
        // here only the step shape is checked.
        let model = built();
        for batch in [
            input(vec![
                group(&[(0, 2000)], &[100; 40]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[(4096, 512)], &[]),
            ]),
            input(vec![
                group(&[], &[100; 12]),
                group(&[], &[200; 11]),
                group(&[], &[50_000; 13]),
                group(&[], &[300; 12]),
            ]),
        ] {
            model.check_input(&batch).unwrap();
        }
        // An over-budget rank runs eager: every rank keeps its own rows.
        let eager = normalize_input(
            &graphs(),
            &input(vec![
                group(&[(0, 2040)], &[100; 40]),
                group(&[], &[200; 5]),
                group(&[], &[]),
                group(&[], &[1]),
            ]),
            131_072,
            None,
        )
        .unwrap();
        assert_eq!(eager.mode, GraphMode::Eager);
        assert_eq!(eager.full.exchange.collective_tokens, vec![2080, 5, 1, 1]);
    }

    /// DeepInfer's own layout on the 1017 config (`examples/benchmark.py`
    /// env: YoCo keep 140): `cache_engine.py` logs a 114,048 B block and a
    /// 9,213,600 B state slot (77 slots at max_num_seqs 64, 149 at 124), and
    /// the DP4 B200 captures size 633,898 / 567,746 blocks from what the
    /// memory rule leaves (`base.py`: kv_cache_size after 2 x the slots).
    #[test]
    fn deepinfer_layout_matches_the_engine_log() {
        let model = cfg();
        let engine = |max_num_seqs| DeepInferEngine {
            num_redundant_experts: 32,
            yoco_keep_tokens: Some(140),
            engram_fetch: false,
            force_load_balance: false,
            prefill_chunk_tokens: None,
            max_num_seqs,
        };
        const BLOCK: u64 = 114_048;
        const SLOT: u64 = 9_213_600;
        for (max_num_seqs, slots, blocks) in [(64u32, 77u64, 633_898u64), (124, 149, 567_746)] {
            let layout = deepinfer_kv_cache_layout(
                &model,
                &model.kv_source_layer_ids,
                &[],
                u64::from(model.num_layers),
                u64::from(deepseek_v41_config::MTP_LAYERS),
                &engine(max_num_seqs),
            );
            // 890 B per token of pages, 891 with the 128 B stride rounding.
            assert_eq!(layout.per_token_bytes(), 890);
            assert_eq!(padded_per_token(&layout), BLOCK / 128);
            assert_eq!(layout.engine.block_tokens, Some(128));
            assert_eq!(layout.engine.fixed_device_bytes, 2 * slots * SLOT + BLOCK);
            // The budget the engine had: its blocks plus both state copies.
            let budget = blocks * BLOCK + 2 * slots * SLOT;
            let usable = (budget - layout.engine.fixed_device_bytes) / BLOCK;
            assert_eq!(usable, blocks - 1, "one block is the engine's");
            // The slot's contents are the model's parts, kept in the slots:
            // the pool charges them only as the fixed bytes above.
            let slotted: Vec<_> = layout
                .parts
                .iter()
                .filter(|part| !part.in_shared_pool())
                .map(|part| (part.name, part.model, part.overhead.stored_in))
                .collect();
            assert_eq!(
                slotted,
                [
                    (
                        "swa",
                        ModelRole::TargetAndDraft,
                        PartStorage::PreallocatedSlots
                    ),
                    (
                        "compressor_ring",
                        ModelRole::Target,
                        PartStorage::PreallocatedSlots
                    ),
                ]
            );
            assert!(layout.pool_parts().all(|part| matches!(
                part.growth,
                crate::contract::kv_layout::KvGrowth::PerToken { .. }
            )));
        }
        // Without YoCo the window holds only window + backtracking rows.
        let plain = DeepInferEngine {
            yoco_keep_tokens: None,
            ..engine(64)
        };
        let layout = deepinfer_kv_cache_layout(
            &model,
            &model.kv_source_layer_ids,
            &[],
            u64::from(model.num_layers),
            u64::from(deepseek_v41_config::MTP_LAYERS),
            &plain,
        );
        assert_eq!(layout.engine.fixed_device_bytes, 2 * 77 * 3_128_928 + BLOCK);
        // The DP arch carries it under engine: deepinfer.
        let mut p = parallel();
        p.deepinfer = Some(engine(64));
        let configs = build_configs(&model, &p, &uniform_demand()).unwrap();
        assert_eq!(padded_per_token(&configs.kv_cache_layout), BLOCK / 128);
    }

    /// Charged bytes per token: each per-token part's padded entry over its
    /// tokens per entry.
    fn padded_per_token(layout: &KvCacheLayout) -> u64 {
        layout
            .parts
            .iter()
            .map(|part| match part.growth {
                crate::contract::kv_layout::KvGrowth::PerToken { tokens_per_entry } => {
                    part.overhead
                        .padded_bytes_per_entry
                        .unwrap_or(part.bytes_per_entry)
                        / u64::from(tokens_per_entry)
                }
                _ => 0,
            })
            .sum()
    }

    #[test]
    fn an_empty_step_passes_only_for_a_back_batching_caller() {
        // The stash's knee probe prices `probe(∅)`: no front, no back entries.
        let model = built();
        let empty = || vec![group(&[], &[]); 4];
        assert!(model.check_input(&input(empty())).is_err());
        model
            .check_input(&UnifiedArchInput {
                back_pass: Some(vec![Vec::new(); 4]),
                ..input(empty())
            })
            .unwrap();
    }
}
