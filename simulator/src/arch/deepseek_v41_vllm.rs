//! DeepSeek-V4.1-Flash in vLLM's measured kernel granularity: TP4 attention,
//! EP4 routed experts, B200 (the fork `servingstudio-alignment-v41` @ 892da0822f,
//! capture 2 = Slurm job 1185).
//!
//! One iteration is one sync spine on the critical TP rank (every rank holds
//! every token after the attention all-reduce):
//!
//! ```text
//! prologue (embedding, its all-reduce, Engram hash)
//! Sum[layer-0 attention, layer-0 FFN, Engram lookups for layers 1 and 14]
//! for layer in 1..40: [Engram block at 1, 14] -> attention(layer) -> MoE FFN
//! head (hc post/collapse, final norm, lm_head, logits AllGather)
//! ```
//!
//! The lookups run on side streams but contend with the layer-0 main path on
//! the same device, so they are charged serially after it; they are compiled
//! and evaluated after that path
//! (`DeepseekV41EngramPrefetchLocalWorklet::compile_joined`).
//!
//! Layer folding: each body layer's type is its attention type (entry, compress
//! ratio, KV source, index role, candidate role) plus whether an Engram block
//! precedes it. Consecutive equal types fold into `Scale{n}`, and a repeated
//! sequence of such runs folds into an outer `Scale{n}` (layers 2-13 are
//! `2 x [KV source, 5 x ratio-2]`, layers 21-36 are
//! `4 x [3 x ratio-1, candidate consumer]`). Two layers only share a body when
//! every field of their type matches, so no fold crosses a ratio, KV/index
//! source, candidate, or Engram boundary.
//!
//! Step shape (vLLM MRV2, [`normalize_step`]): a uniform decode batch replays
//! the FULL graph of its padded request count ([`DeepseekV41CudaGraphs`], from
//! the selector's `cudagraph_capture_sizes` and `max_num_seqs`),
//! any other batch the PIECEWISE graph of its padded token count, and batches
//! past the capture limit run eager. FULL graphs keep the attention aux stream
//! and, at most 16 rows, take the mHC overlap path at every fused mHC boundary.
//!
//! Decoder SWA bounded replay ([`BoundedReplay`], on by default): eager steps
//! with a long prefill chunk and PIECEWISE steps of 768+ rows run layer 20's KV
//! write over every row, then layers 20-39 on each request's last 128 rows
//! (gathered, then scattered back after the last hc post).
//!
//! Routed demand: every MoE layer shares one `ExpertDemand` over all 40 routed
//! layers (the capture's token corpus, `routing = corpus`), priced on the busiest
//! EP rank (`folded_rank_position = 0`).
//!
//! Model config: `model/config/deepseek_v41_flash.json` is the HF checkpoint's
//! `text_config` (snapshot dba1be0a40aa45a94ad051997016db3960a90277) flattened to
//! the top level, with the top-level `architectures`, `dtype` (as `torch_dtype`)
//! and `quantization_config` kept and the vision tower dropped.

use std::sync::Arc;

use anyhow::Result;

use crate::contract::{IterwiseUnifiedModel, UnifiedArchInput};
use crate::contract::kv_layout::KvCacheLayout;
use crate::unison::op::compound::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::{ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput};
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, SlotInput,
};
use crate::unison::op::compound::dspark_markov_step::{eval_or_zero, placeholder};
use crate::unison::model::deepseek_v41::config::DeepseekV41AttentionTpWorkletInput;
use crate::worklet::{
    DeepseekV41AttentionTpWorklet, DeepseekV41AttentionTpWorkletConfig,
    DeepseekV41AttentionTpWorkletResolved, DeepseekV41EngramPrefetchLocalWorklet,
    DeepseekV41EngramPrefetchLocalWorkletConfig, DeepseekV41EngramPrefetchLocalWorkletInput,
    DeepseekV41EngramPrefetchLocalWorkletResolved, DeepseekV41EngramTpWorklet,
    DeepseekV41EngramTpWorkletConfig, DeepseekV41EngramTpWorkletInput,
    DeepseekV41EngramTpWorkletResolved, DeepseekV41HeadTpWorklet, DeepseekV41HeadTpWorkletConfig,
    DeepseekV41HeadTpWorkletInput, DeepseekV41HeadTpWorkletResolved, DeepseekV41MoeFfnEpWorklet,
    DeepseekV41MoeFfnEpWorkletConfig, DeepseekV41MoeFfnEpWorkletInput,
    DeepseekV41MoeFfnEpWorkletResolved, DeepseekV41PrologueTpWorklet,
    DeepseekV41PrologueTpWorkletConfig, DeepseekV41PrologueTpWorkletInput,
    DeepseekV41PrologueTpWorkletResolved,
};
use crate::unison::model::deepseek_v41::config::{
    ALL_GATHER_PROXY_BACKENDS, ALL_REDUCE_BACKENDS, BoundedReplay, DeepseekV41CudaGraphs,
    DeepseekV41ModelCfg, DeepseekV41Step, DeepseekV41VllmParallel, ELEMENTWISE_BACKENDS,
    ENGRAM_LOOKUP_BACKENDS, ENGRAM_TABLE_ROWS_RANK0, FP32_GEMM_BACKENDS, GraphMode,
    INDEX_LOGITS_BACKENDS, KV_BLOCK_SIZE, KV_INSERT_BACKENDS, LM_HEAD_BACKENDS, LayerInput,
    LayerKind, MEGA_ATTN_BACKENDS, MHC_BACKENDS, MHC_TILELANG_BACKENDS, MOE_BACKENDS,
    MXFP8_GEMM_BACKENDS, MXFP8_PREQUANTIZED_GEMM_BACKENDS, NormalizedInput, PADDED_HEADS,
    PREFILL_CHUNK_SIZE, RATIO1_INDEX_PAGE_FALLBACK, SWAPAB_ATTN_BACKENDS, SWA_BLOCK_SIZE, TP_SIZE,
    WO_A_BACKENDS, engine_rules, fit_failed, group_back_pairs, kv_cache_layout, layer_input,
    normalize_step,
};

/// `wkv` output width of the Engram block (captured MXFP8 GEMM 6144 -> 25600).
const ENGRAM_WKV_OUT: u32 = 25_600;

/// The fork's `VLLM_MOE_SKIP_PADDING` default (`vllm/envs.py`, on): graph and
/// DP padding rows get top-k id -1 and skip the routed experts.
pub(crate) const MOE_SKIP_PADDING: bool = true;
/// The layer fold: `Body` is one built body layer standing for `layers`;
/// `Repeat` is `Scale{n}` over a sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FoldPlan {
    Body { kind: LayerKind, layers: Vec<u32> },
    Repeat { n: u32, body: Vec<FoldPlan> },
}

impl FoldPlan {
    fn kind_sequence(&self) -> Vec<LayerKind> {
        match self {
            Self::Body { kind, .. } => vec![*kind],
            Self::Repeat { n, body } => {
                let once: Vec<_> = body.iter().flat_map(FoldPlan::kind_sequence).collect();
                (0..*n).flat_map(|_| once.clone()).collect()
            }
        }
    }

    fn same_shape(&self, other: &Self) -> bool {
        self.kind_sequence() == other.kind_sequence()
    }

    /// Merge `other` (same shape) into `self`: bodies absorb its layers.
    fn absorb(&mut self, other: &Self) {
        match (self, other) {
            (Self::Body { layers, .. }, Self::Body { layers: more, .. }) => {
                layers.extend_from_slice(more)
            }
            (Self::Repeat { body, .. }, Self::Repeat { body: more, .. }) => {
                for (mine, theirs) in body.iter_mut().zip(more) {
                    mine.absorb(theirs);
                }
            }
            _ => unreachable!("absorb requires the same shape"),
        }
    }
}

/// Longest repeated sequence of run-length items tried by [`fold_layers`].
const MAX_FOLD_PERIOD: usize = 4;

/// Fold `(layer, kind)` in order: run-length encode equal kinds into
/// `Scale{n}`, then fold consecutive repeats of 2..=4 such items into an outer
/// `Scale{n}`. Expanding the result reproduces the input kind sequence.
pub fn fold_layers(layers: &[(u32, LayerKind)]) -> Vec<FoldPlan> {
    let mut items: Vec<FoldPlan> = Vec::new();
    let mut index = 0;
    while index < layers.len() {
        let (first, kind) = layers[index];
        let mut run = vec![first];
        while index + run.len() < layers.len() && layers[index + run.len()].1 == kind {
            run.push(layers[index + run.len()].0);
        }
        index += run.len();
        let n = run.len() as u32;
        let body = FoldPlan::Body { kind, layers: run };
        items.push(if n == 1 {
            body
        } else {
            FoldPlan::Repeat {
                n,
                body: vec![body],
            }
        });
    }

    let mut folded = Vec::new();
    let mut index = 0;
    while index < items.len() {
        let mut best = (1, 1);
        for period in 2..=MAX_FOLD_PERIOD {
            let mut reps = 1;
            while index + (reps + 1) * period <= items.len()
                && (0..period).all(|offset| {
                    items[index + offset].same_shape(&items[index + reps * period + offset])
                })
            {
                reps += 1;
            }
            if reps >= 2 && reps * period > best.0 * best.1 {
                best = (period, reps);
            }
        }
        let (period, reps) = best;
        if reps == 1 {
            folded.push(items[index].clone());
            index += 1;
            continue;
        }
        let mut body: Vec<FoldPlan> = items[index..index + period].to_vec();
        for rep in 1..reps {
            for offset in 0..period {
                body[offset].absorb(&items[index + rep * period + offset]);
            }
        }
        folded.push(FoldPlan::Repeat {
            n: reps as u32,
            body,
        });
        index += period * reps;
    }
    folded
}

/// One body layer's worklet configs.
#[derive(Clone)]
pub struct DeepseekV41LayerConfig {
    pub layers: Vec<u32>,
    pub engram: Option<DeepseekV41EngramTpWorkletConfig>,
    pub attention: DeepseekV41AttentionTpWorkletConfig,
    pub ffn: DeepseekV41MoeFfnEpWorkletConfig,
    /// `Some`: DeepGEMM's mega MoE (one GPU's whole EP group) replaces
    /// [`Self::ffn`], which then only carries the geometry.
    pub mega: Option<crate::worklet::DeepseekV41MegaMoeFfnDpEpWorkletConfig>,
}

/// Fold plan with each body replaced by its index into the body list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PlanNode {
    Body(usize),
    Repeat { n: u32, body: Vec<PlanNode> },
}

pub struct DeepseekV41VllmConfigs {
    pub prologue: DeepseekV41PrologueTpWorkletConfig,
    pub engram_prefetch: DeepseekV41EngramPrefetchLocalWorkletConfig,
    pub layer0: DeepseekV41LayerConfig,
    /// Bodies of layers 1..40, in first-visit order of `plan`.
    pub bodies: Vec<DeepseekV41LayerConfig>,
    plan: Vec<PlanNode>,
    pub head: DeepseekV41HeadTpWorkletConfig,
    pub kv_cache_layout: KvCacheLayout,
    /// `Some` with `decoder_swa_bounded_replay` on.
    pub replay: Option<DeepseekV41ReplayConfig>,
    /// Per body: evaluated on the replay batch (all layers at or past the cut).
    pub late_bodies: Vec<bool>,
    /// The captured graphs, decode query length 1 (no speculation).
    pub graphs: DeepseekV41CudaGraphs,
}

/// The bounded-replay boundary: the cut layer's `write_kv` over every row,
/// the gather into the replay batch, and the scatter of its outputs back.
#[derive(Clone)]
pub struct DeepseekV41ReplayConfig {
    pub rule: BoundedReplay,
    /// Index into `bodies` of the cut layer's body (exactly the cut layer).
    pub cut_body: usize,
    /// The cut layer's attention config, run with `write_kv_only`.
    pub write_kv: DeepseekV41AttentionTpWorkletConfig,
    /// `index_select` of the layer inputs (hidden, residual streams, mixes,
    /// positions, ids) by the replay rows, per replay row.
    pub gather: ElementwiseKernelConfig,
    /// `new_zeros(..).index_copy_` of the outputs (hc streams, pre-mix, any
    /// aux hidden states) back to batch rows, per batch row. A drafter that
    /// captures late aux hidden states widens it.
    pub scatter: ElementwiseKernelConfig,
}

impl DeepseekV41ReplayConfig {
    pub(crate) fn new(
        rule: BoundedReplay,
        cut_body: usize,
        write_kv: DeepseekV41AttentionTpWorkletConfig,
        model: &DeepseekV41ModelCfg,
        gpu: &str,
    ) -> Self {
        let (hidden, hc) = (model.hidden_size, model.hc_mult);
        // hidden (bf16) + residual hc streams (bf16) + pre/post (hc) and res
        // (hc x hc) fp32 mixes + int64 position + int32 id.
        let gathered = hidden * 2 + hc * hidden * 2 + (2 * hc + hc * hc) * 4 + 8 + 4;
        // hc streams (bf16) + the last FFN's pre-mix (hc fp32).
        let scattered = hc * hidden * 2 + hc * 4;
        Self {
            rule,
            cut_body,
            write_kv,
            gather: placeholder(ELEMENTWISE_BACKENDS, gpu, gathered, gathered),
            scatter: placeholder(ELEMENTWISE_BACKENDS, gpu, scattered, scattered),
        }
    }
}

pub struct DeepseekV41LayerResolved {
    layers: Vec<u32>,
    engram: Option<DeepseekV41EngramTpWorkletResolved>,
    attention: DeepseekV41AttentionTpWorkletResolved,
    ffn: LayerFfnResolved,
}

/// The FFN a body runs: the vLLM fork's fused MoE worklet, or DeepGEMM's mega
/// MoE over the GPU's EP group.
enum LayerFfnResolved {
    Vllm(DeepseekV41MoeFfnEpWorkletResolved),
    Mega(crate::worklet::DeepseekV41MegaMoeFfnDpEpWorkletResolved),
}

enum LayerFfn {
    Vllm(DeepseekV41MoeFfnEpWorklet),
    Mega(crate::worklet::DeepseekV41MegaMoeFfnDpEpWorklet),
}

pub struct DeepseekV41VllmResolved {
    prologue: DeepseekV41PrologueTpWorkletResolved,
    engram_prefetch: DeepseekV41EngramPrefetchLocalWorkletResolved,
    layer0: DeepseekV41LayerResolved,
    bodies: Vec<DeepseekV41LayerResolved>,
    plan: Vec<PlanNode>,
    head: DeepseekV41HeadTpWorkletResolved,
    kv_cache_layout: KvCacheLayout,
    replay: Option<DeepseekV41ReplayResolved>,
    late_bodies: Vec<bool>,
    graphs: DeepseekV41CudaGraphs,
}

pub struct DeepseekV41ReplayResolved {
    rule: BoundedReplay,
    cut_body: usize,
    write_kv: DeepseekV41AttentionTpWorkletResolved,
    gather: ElementwiseKernelConfig,
    scatter: ElementwiseKernelConfig,
}

pub fn build_configs(
    model: &DeepseekV41ModelCfg,
    parallel: &DeepseekV41VllmParallel,
    demand: &ExpertDemand,
) -> std::result::Result<DeepseekV41VllmConfigs, BuildError> {
    let rules = engine_rules(model, parallel, demand)?;
    let layer0_kind = model.layer_kind(0);
    let tail: Vec<(u32, LayerKind)> = (1..model.num_layers)
        .map(|layer| (layer, model.layer_kind(layer)))
        .collect();
    let fold = fold_layers(&tail);
    let mut bodies = Vec::new();
    let plan = index_plan(&fold, &mut |kind, layers| {
        bodies.push(layer_config(model, parallel, demand, kind, layers.to_vec()));
        bodies.len() - 1
    });
    let gpu = parallel.gpu_name.clone();
    let (replay, late_bodies) = if let Some(rule) = rules.replay {
        let late_bodies = bodies
            .iter()
            .map(|body: &DeepseekV41LayerConfig| rule.is_late(&body.layers))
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
        (
            Some(DeepseekV41ReplayConfig::new(
                rule, cut_body, write_kv, model, &gpu,
            )),
            late_bodies,
        )
    } else {
        (None, vec![false; bodies.len()])
    };
    Ok(DeepseekV41VllmConfigs {
        prologue: DeepseekV41PrologueTpWorkletConfig {
            tp_size: parallel.tp_size,
            hidden_size: model.hidden_size.into(),
            engram_num_heads: model.engram_hash_heads,
            // Launch-bound metadata: left to the framework-overhead term.
            metadata_bytes_per_token: None,
            gpu_name: gpu.clone(),
            all_reduce_backends: ALL_REDUCE_BACKENDS.to_vec(),
            elementwise_backends: ELEMENTWISE_BACKENDS.to_vec(),
        },
        engram_prefetch: DeepseekV41EngramPrefetchLocalWorkletConfig {
            tp_size: parallel.tp_size,
            engram_num_heads: model.engram_hash_heads,
            engram_head_dim: model.engram_head_dim,
            quant_block_size: 32,
            table_rows: ENGRAM_TABLE_ROWS_RANK0,
            residency: "host_uva".into(),
            weight_dtype: DType::Fp8E4m3,
            gpu_name: gpu.clone(),
            backends: ENGRAM_LOOKUP_BACKENDS.to_vec(),
        },
        layer0: layer_config(model, parallel, demand, layer0_kind, vec![0]),
        bodies,
        plan,
        head: DeepseekV41HeadTpWorkletConfig {
            tp_size: parallel.tp_size,
            hidden_size: model.hidden_size.into(),
            hc_mult: model.hc_mult,
            vocab_size: model.vocab_size,
            gpu_name: gpu,
            lm_head_backends: LM_HEAD_BACKENDS.to_vec(),
            all_gather_backends: ALL_GATHER_PROXY_BACKENDS.to_vec(),
            elementwise_backends: ELEMENTWISE_BACKENDS.to_vec(),
            mhc_post_backends: None,
            lm_head_fp32_backends: None,
        },
        kv_cache_layout: rules.kv_cache_layout,
        replay,
        late_bodies,
        graphs: rules.graphs,
    })
}

pub(crate) fn index_plan(
    fold: &[FoldPlan],
    push: &mut impl FnMut(LayerKind, &[u32]) -> usize,
) -> Vec<PlanNode> {
    fold.iter()
        .map(|node| match node {
            FoldPlan::Body { kind, layers } => PlanNode::Body(push(*kind, layers)),
            FoldPlan::Repeat { n, body } => PlanNode::Repeat {
                n: *n,
                body: index_plan(body, push),
            },
        })
        .collect()
}

pub(crate) fn layer_config(
    model: &DeepseekV41ModelCfg,
    parallel: &DeepseekV41VllmParallel,
    demand: &ExpertDemand,
    kind: LayerKind,
    layers: Vec<u32>,
) -> DeepseekV41LayerConfig {
    let gpu = parallel.gpu_name.clone();
    DeepseekV41LayerConfig {
        layers,
        engram: kind.engram.then(|| DeepseekV41EngramTpWorkletConfig {
            tp_size: parallel.tp_size,
            hidden_size: model.hidden_size.into(),
            hc_mult: model.hc_mult,
            engram_num_heads: model.engram_hash_heads,
            engram_head_dim: model.engram_head_dim,
            wkv_out_dim: ENGRAM_WKV_OUT.into(),
            gpu_name: gpu.clone(),
            gemm_backends: MXFP8_GEMM_BACKENDS.to_vec(),
            all_gather_backends: ALL_GATHER_PROXY_BACKENDS.to_vec(),
            elementwise_backends: ELEMENTWISE_BACKENDS.to_vec(),
            engram_gate_backends: None,
            max_rank_tokens: parallel.max_num_batched_tokens,
            mhc_unfused_backends: None,
            attn_norm_backends: None,
            consumer: true,
        }),
        attention: DeepseekV41AttentionTpWorkletConfig {
            layer: kind.attention,
            tp_size: parallel.tp_size,
            serialize_streams: parallel.serialize_streams,
            hidden_size: model.hidden_size.into(),
            hc_mult: model.hc_mult,
            num_attention_heads: model.num_attention_heads.into(),
            padded_heads: PADDED_HEADS.into(),
            head_dim: model.head_dim.into(),
            rope_dim: model.rope_dim.into(),
            q_lora_rank: model.q_lora_rank.into(),
            o_lora_rank: model.o_lora_rank.into(),
            o_groups: model.o_groups.into(),
            index_num_heads: model.index_num_heads.into(),
            index_head_dim: model.index_head_dim.into(),
            index_topk: model.index_topk,
            window_size: model.sliding_window,
            // `kv_block_size` only sizes the index page (`kv_block_size / ratio`).
            kv_block_size: if kind.attention.compress_ratio == 1 {
                RATIO1_INDEX_PAGE_FALLBACK
            } else {
                KV_BLOCK_SIZE
            },
            swa_block_size: SWA_BLOCK_SIZE,
            max_model_len: parallel.max_model_len,
            max_num_batched_tokens: parallel.max_num_batched_tokens,
            prefill_chunk_size: PREFILL_CHUNK_SIZE,
            gpu_name: gpu.clone(),
            mhc_backends: MHC_BACKENDS.to_vec(),
            mhc_tilelang_backends: MHC_TILELANG_BACKENDS.to_vec(),
            gemm_backends: MXFP8_GEMM_BACKENDS.to_vec(),
            prequantized_gemm_backends: MXFP8_PREQUANTIZED_GEMM_BACKENDS.to_vec(),
            fp32_gemm_backends: FP32_GEMM_BACKENDS.to_vec(),
            kv_insert_backends: KV_INSERT_BACKENDS.to_vec(),
            mega_attn_backends: MEGA_ATTN_BACKENDS.to_vec(),
            swapab_attn_backends: SWAPAB_ATTN_BACKENDS.to_vec(),
            wo_a_backends: WO_A_BACKENDS.to_vec(),
            all_reduce_backends: ALL_REDUCE_BACKENDS.to_vec(),
            index_logits_prefill_backends: INDEX_LOGITS_BACKENDS.to_vec(),
            index_logits_decode_backends: INDEX_LOGITS_BACKENDS.to_vec(),
            elementwise_backends: ELEMENTWISE_BACKENDS.to_vec(),
            deepinfer: None,
        },
        ffn: DeepseekV41MoeFfnEpWorkletConfig {
            tp_size: parallel.tp_size,
            ep_size: parallel.ep_size,
            serialize_streams: parallel.serialize_streams,
            hidden_size: model.hidden_size.into(),
            hc_mult: model.hc_mult,
            num_experts: model.num_experts.into(),
            top_k: model.top_k,
            moe_intermediate_size: model.moe_intermediate_size.into(),
            shared_intermediate_size: (model.num_shared_experts * model.moe_intermediate_size)
                .into(),
            gpu_name: gpu,
            mhc_backends: MHC_BACKENDS.to_vec(),
            mhc_tilelang_backends: MHC_TILELANG_BACKENDS.to_vec(),
            router_backends: FP32_GEMM_BACKENDS.to_vec(),
            gemm_backends: MXFP8_GEMM_BACKENDS.to_vec(),
            moe_backends: MOE_BACKENDS.to_vec(),
            all_reduce_backends: ALL_REDUCE_BACKENDS.to_vec(),
            elementwise_backends: ELEMENTWISE_BACKENDS.to_vec(),
            moe_input_dtype: DType::Bf16,
            weight_format: DType::Mxfp4E2m1,
            group_size: 32,
            // Finished top-k ids come in; the router already applied the
            // routed scaling, so the kernel sees 1/1 and no grouping.
            routing_method: "precomputed_dsv4".into(),
            n_group: 1,
            topk_group: 1,
            routed_scaling_numerator: 1,
            routed_scaling_denominator: 1,
            expert_demand: demand.clone(),
            folded_rank_position: 0,
            skip_padding_rows: MOE_SKIP_PADDING,
        },
        mega: None,
    }
}

pub(crate) fn resolve_layer(config: &DeepseekV41LayerConfig) -> DeepseekV41LayerResolved {
    DeepseekV41LayerResolved {
        layers: config.layers.clone(),
        engram: config
            .engram
            .as_ref()
            .map(DeepseekV41EngramTpWorklet::resolve_config),
        attention: DeepseekV41AttentionTpWorklet::resolve_config(&config.attention),
        ffn: match &config.mega {
            Some(mega) => LayerFfnResolved::Mega(
                crate::worklet::DeepseekV41MegaMoeFfnDpEpWorklet::resolve_config(mega),
            ),
            None => LayerFfnResolved::Vllm(DeepseekV41MoeFfnEpWorklet::resolve_config(&config.ffn)),
        },
    }
}

pub fn resolve_configs(configs: &DeepseekV41VllmConfigs) -> DeepseekV41VllmResolved {
    DeepseekV41VllmResolved {
        prologue: DeepseekV41PrologueTpWorklet::resolve_config(&configs.prologue),
        engram_prefetch: DeepseekV41EngramPrefetchLocalWorklet::resolve_config(
            &configs.engram_prefetch,
        ),
        layer0: resolve_layer(&configs.layer0),
        bodies: configs.bodies.iter().map(resolve_layer).collect(),
        plan: configs.plan.clone(),
        head: DeepseekV41HeadTpWorklet::resolve_config(&configs.head),
        kv_cache_layout: configs.kv_cache_layout.clone(),
        replay: configs
            .replay
            .as_ref()
            .map(|replay| DeepseekV41ReplayResolved {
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

/// One built body layer: optional Engram block, attention, MoE FFN.
pub(crate) struct DeepseekV41LayerBody {
    name: String,
    layers: Vec<u32>,
    engram: Option<DeepseekV41EngramTpWorklet>,
    attention: DeepseekV41AttentionTpWorklet,
    ffn: LayerFfn,
}

impl DeepseekV41LayerBody {
    pub(crate) fn build(
        model_name: &str,
        resolved: DeepseekV41LayerResolved,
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
                LayerFfnResolved::Vllm(ffn) => LayerFfn::Vllm(DeepseekV41MoeFfnEpWorklet::build(
                    format!("{name}.ffn"),
                    ffn,
                    bridge,
                )?),
                LayerFfnResolved::Mega(mega) => LayerFfn::Mega(
                    crate::worklet::DeepseekV41MegaMoeFfnDpEpWorklet::build(
                        format!("{name}.ffn"),
                        mega,
                        bridge,
                    )?,
                ),
            },
            layers: resolved.layers,
            name,
        })
    }

    pub(crate) fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let mut children = Vec::new();
        if let Some(engram) = &self.engram {
            children.push(engram.compile(builder));
        }
        children.push(self.attention.compile(builder));
        match &self.ffn {
            LayerFfn::Vllm(ffn) => children.push(ffn.compile(builder)),
            // One GPU is the whole group: its local launches, then the kernel.
            LayerFfn::Mega(mega) => {
                children.extend(mega.compile_local(builder));
                children.push(mega.compile_exchange(builder));
            }
        }
        CostNode::Labeled {
            label: format!("{} [layers {:?}]", self.name, self.layers),
            child: Box::new(CostNode::Sum(children)),
        }
    }

    /// A layer group that runs no rows this step (the late layers of a
    /// deferred back pass with an empty stash, or a back-only step's front
    /// layers) costs nothing; it is walked with a one-row placeholder to keep
    /// the slot order.
    pub(crate) fn eval(&self, input: &LayerInput, evaluator: &mut Evaluator) {
        if input.rows == 0 {
            let start = evaluator.filled();
            self.eval_rows(&placeholder_layer_input(), evaluator);
            evaluator.zero_from(start);
            return;
        }
        self.eval_rows(input, evaluator);
    }

    fn eval_rows(&self, input: &LayerInput, evaluator: &mut Evaluator) {
        if let Some(engram) = &self.engram {
            engram.eval(
                &DeepseekV41EngramTpWorkletInput {
                    num_tokens: input.rows,
                },
                evaluator,
            );
        }
        self.attention.eval(&input.attention, evaluator);
        match &self.ffn {
            LayerFfn::Vllm(ffn) => ffn.eval(
                &DeepseekV41MoeFfnEpWorkletInput {
                    num_tokens: input.rows,
                    scheduled_tokens: input.scheduled_rows,
                    mhc_overlap: input.attention.mhc_overlap,
                },
                evaluator,
            ),
            LayerFfn::Mega(mega) => {
                let rank = crate::unison::model::deepseek_v41::data_parallel::DeepseekV41MoeFfnDpRankInput {
                    num_tokens: input.rows,
                    scheduled_tokens: input.scheduled_rows,
                    mhc_overlap: input.attention.mhc_overlap,
                };
                mega.eval_local(&rank, evaluator);
                mega.eval_exchange(
                    &crate::unison::model::deepseek_v41::data_parallel::DeepseekV41MoeFfnDpEpWorkletInput {
                        ranks: vec![rank],
                        collective_tokens: vec![input.rows],
                    },
                    evaluator,
                );
            }
        }
    }
}

/// The built bounded-replay boundary ([`DeepseekV41ReplayConfig`]).
struct DeepseekV41ReplayBoundary {
    cut_body: usize,
    write_kv: DeepseekV41AttentionTpWorklet,
    gather: Op<ElementwiseKernel>,
    scatter: Op<ElementwiseKernel>,
}

pub struct DeepseekV41VllmModel {
    name: String,
    prologue: DeepseekV41PrologueTpWorklet,
    engram_prefetch: DeepseekV41EngramPrefetchLocalWorklet,
    layer0: DeepseekV41LayerBody,
    bodies: Vec<DeepseekV41LayerBody>,
    plan: Vec<PlanNode>,
    head: DeepseekV41HeadTpWorklet,
    serialize_streams: bool,
    /// Longest request context; longer inputs are refused.
    max_model_len: u32,
    kv_cache_layout: KvCacheLayout,
    replay_rule: Option<BoundedReplay>,
    replay: Option<DeepseekV41ReplayBoundary>,
    late_bodies: Vec<bool>,
    graphs: DeepseekV41CudaGraphs,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
}

pub fn build(
    name: String,
    resolved: DeepseekV41VllmResolved,
    bridge: &PerfApiBridge,
) -> std::result::Result<DeepseekV41VllmModel, BuildError> {
    let serialize_streams = resolved.layer0.attention.raw_cfg.serialize_streams;
    let max_model_len = resolved.layer0.attention.raw_cfg.max_model_len;
    let bodies = resolved
        .bodies
        .into_iter()
        .map(|body| DeepseekV41LayerBody::build(&name, body, bridge))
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
            Some(DeepseekV41ReplayBoundary {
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
    let mut model = DeepseekV41VllmModel {
        prologue: DeepseekV41PrologueTpWorklet::build(
            format!("{name}.prologue"),
            resolved.prologue,
            bridge,
        )?,
        engram_prefetch: DeepseekV41EngramPrefetchLocalWorklet::build(
            format!("{name}.engram_prefetch"),
            resolved.engram_prefetch,
            bridge,
        )?,
        layer0: DeepseekV41LayerBody::build(&name, resolved.layer0, bridge)?,
        bodies,
        plan: resolved.plan,
        head: DeepseekV41HeadTpWorklet::build(format!("{name}.head"), resolved.head, bridge)?,
        serialize_streams,
        max_model_len,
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

impl DeepseekV41VllmModel {
    pub fn cost_tree(&self) -> CostTree {
        let mut builder = CostTreeBuilder::new();
        let sections = self.compile_sections(&mut builder);
        let root = CostNode::Labeled {
            label: format!(
                "{} (DeepseekV41VllmModel) [TP4 attention, EP4 experts; {} unique bodies over 40 layers; bounded_replay={}; serialize_streams={}]",
                self.name,
                self.bodies.len() + 1,
                self.replay.is_some(),
                self.serialize_streams,
            ),
            child: Box::new(CostNode::Sum(sections)),
        };
        builder.finish(root)
    }

    /// The target forward, prologue to head, in evaluation order; a wrapper
    /// (the DSpark drafter) sums these with its own sections.
    pub(crate) fn compile_sections(&self, builder: &mut CostTreeBuilder) -> Vec<CostNode> {
        let mut sections = vec![self.prologue.compile(builder)];
        // Hash -> layer-1 consumer: layer 0 plus the two contending Engram
        // lookups, which are minted after it.
        let main_path = self.layer0.compile(builder);
        sections.push(self.engram_prefetch.compile_joined(builder, main_path));
        sections.extend(self.compile_plan(&self.plan, builder));
        if let Some(replay) = &self.replay {
            sections.push(replay.scatter.compile(builder));
        }
        sections.push(self.head.compile(builder));
        sections
    }

    fn compile_plan(&self, plan: &[PlanNode], builder: &mut CostTreeBuilder) -> Vec<CostNode> {
        let mut out = Vec::with_capacity(plan.len());
        for node in plan {
            match node {
                PlanNode::Body(index) => {
                    if let Some(replay) = self.replay.as_ref().filter(|r| r.cut_body == *index) {
                        out.push(replay.write_kv.compile(builder));
                        out.push(replay.gather.compile(builder));
                    }
                    out.push(self.bodies[*index].compile(builder));
                }
                PlanNode::Repeat { n, body } => {
                    let children = self.compile_plan(body, builder);
                    out.push(CostNode::Scale {
                        n: *n,
                        child: Box::new(if children.len() == 1 {
                            children.into_iter().next().unwrap()
                        } else {
                            CostNode::Sum(children)
                        }),
                    });
                }
            }
        }
        out
    }

    fn eval_plan(&self, plan: &[PlanNode], input: &NormalizedInput, evaluator: &mut Evaluator) {
        for node in plan {
            match node {
                PlanNode::Body(index) => {
                    if let Some(replay) = self.replay.as_ref().filter(|r| r.cut_body == *index) {
                        // `write_kv` and the gather run only on replay steps.
                        let write_kv = if input.replay.is_some() {
                            DeepseekV41AttentionTpWorkletInput {
                                write_kv_only: true,
                                ..input.full.attention.clone()
                            }
                        } else {
                            DeepseekV41AttentionTpWorkletInput {
                                num_tokens: 0,
                                prefill_query_context_pairs: Vec::new(),
                                decode_kv_lens: Vec::new(),
                                aux_stream_live: false,
                                full_graph: false,
                                mhc_overlap: false,
                                write_kv_only: true,
                                kv_written: false,
                            }
                        };
                        replay.write_kv.eval(&write_kv, evaluator);
                        let gathered = input.replay.as_ref().map_or(0, |late| late.rows);
                        eval_or_zero(
                            &replay.gather,
                            ElementwiseKernelInput {
                                num_tokens: gathered,
                            },
                            gathered == 0,
                            evaluator,
                        );
                    }
                    let body_input = match &input.replay {
                        Some(late) if self.late_bodies[*index] => late,
                        _ => &input.full,
                    };
                    self.bodies[*index].eval(body_input, evaluator)
                }
                PlanNode::Repeat { body, .. } => self.eval_plan(body, input, evaluator),
            }
        }
    }

    /// Evaluate the target forward's sections (see [`Self::compile_sections`]).
    pub(crate) fn eval_sections(&self, input: &NormalizedInput, evaluator: &mut Evaluator) {
        let rows = input.full.rows;
        self.prologue.eval(
            &DeepseekV41PrologueTpWorkletInput { num_tokens: rows },
            evaluator,
        );
        self.layer0.eval(&input.full, evaluator);
        self.engram_prefetch.eval(
            &DeepseekV41EngramPrefetchLocalWorkletInput { num_tokens: rows },
            evaluator,
        );
        self.eval_plan(&self.plan, input, evaluator);
        if let Some(replay) = &self.replay {
            let scattered = input.scatter_rows();
            eval_or_zero(
                &replay.scatter,
                ElementwiseKernelInput {
                    num_tokens: scattered,
                },
                scattered == 0,
                evaluator,
            );
        }
        self.head.eval(
            &DeepseekV41HeadTpWorkletInput {
                num_tokens: input.head_rows(),
                mhc_post_rows: input.replay.as_ref().map_or(rows, |late| late.rows),
                logits_rows: input.logits_rows,
            },
            evaluator,
        );
    }

    /// The step a no-spec batch runs: every decode request is one query row.
    pub(crate) fn normalize(&self, batch: &UnifiedArchInput) -> Result<NormalizedInput, String> {
        let step = DeepseekV41Step::from_unified(batch, self.max_model_len)?;
        let logits_rows = step.request_count();
        let back = group_back_pairs(batch, self.max_model_len)?;
        Ok(normalize_step(
            &self.graphs,
            &step,
            1,
            logits_rows,
            self.replay_rule.as_ref(),
            back.as_deref(),
        ))
    }

    pub fn max_model_len(&self) -> u32 {
        self.max_model_len
    }

    pub fn replay_rule(&self) -> Option<&BoundedReplay> {
        self.replay_rule.as_ref()
    }

    /// The captured graphs (decode query length 1); a speculative wrapper
    /// derives its own with [`DeepseekV41CudaGraphs::new`] from the same sizes.
    pub fn graphs(&self) -> &DeepseekV41CudaGraphs {
        &self.graphs
    }

    fn eval_into(&self, batch: &UnifiedArchInput, evaluator: &mut Evaluator) {
        let input = self
            .normalize(batch)
            .unwrap_or_else(|reason| panic!("invalid DeepSeek-V4.1 input: {reason}"));
        self.eval_sections(&input, evaluator);
    }
}

impl IterwiseUnifiedModel for DeepseekV41VllmModel {
    fn check_input(&self, batch: &UnifiedArchInput) -> std::result::Result<(), String> {
        self.normalize(batch).map(|_| ())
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
        TP_SIZE as u16
    }

    fn num_attn_dp_groups(&self) -> u16 {
        1
    }

    fn num_attn_shards(&self) -> u16 {
        TP_SIZE as u16
    }
}

/// A one-row prefill, the input a zero-row layer group is walked with.
pub(crate) fn placeholder_layer_input() -> LayerInput {
    layer_input(GraphMode::Eager, 1, vec![(1, 1)], &[])
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use std::path::Path;
    use crate::arch_selector::config::ModelSpec;
    use crate::unison::model::deepseek_v41::config::{
        DeepseekV41AttentionEntry, JsonDeepseekV41Config, MAX_BATCHED_TOKENS, MAX_NUM_SEQS,
        resolve_max_model_len, vllm_default_cudagraph_capture_sizes,
    };
    use crate::contract::ArchGroupInput;
    use crate::timing::LeafDesc;

    use crate::worklet::deepseek_v41_attention_tp::production_layer;
    use crate::worklet::deepseek_v41_common::SERIAL_COPY_SUFFIX;

    /// The GPU of the capture the profile rows were measured for.
    const GPU_NAME: &str = "NVIDIA B200";
    /// The capture's `--max-model-len`, which its profile rows are keyed on.
    const CAPTURED_MAX_MODEL_LEN: u32 = 131_072;
    const CONFIG: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/model/config/deepseek_v41_flash.json"
    );

    fn spec() -> ModelSpec {
        ModelSpec {
            model_config: CONFIG.into(),
            num_layers: None,
            sim_num_layers: None,
            fp8: true,
            unison: false,
        }
    }

    fn model_cfg() -> DeepseekV41ModelCfg {
        DeepseekV41ModelCfg::from_json(Path::new(CONFIG), &spec()).unwrap()
    }

    fn raw_json() -> serde_json::Value {
        serde_json::from_str(&std::fs::read_to_string(CONFIG).unwrap()).unwrap()
    }

    fn parallel() -> DeepseekV41VllmParallel {
        DeepseekV41VllmParallel {
            tp_size: 4,
            ep_size: 4,
            gpu_name: GPU_NAME.into(),
            serialize_streams: false,
            decoder_swa_bounded_replay: true,
            max_model_len: CAPTURED_MAX_MODEL_LEN,
            max_num_batched_tokens: MAX_BATCHED_TOKENS,
            cudagraph_capture_sizes: vllm_default_cudagraph_capture_sizes(2048),
        }
    }

    fn uniform_demand() -> ExpertDemand {
        ExpertDemand::Popularity {
            layerwise_global_ppm: vec![vec![1_000_000 / 384; 384]; 40],
        }
    }

    #[test]
    fn checkpoint_config_loads_with_the_exact_v41_identity() {
        let cfg = model_cfg();
        assert_eq!(cfg.num_layers, 40);
        assert_eq!(cfg.hidden_size, 5120);
        assert_eq!(
            (cfg.num_experts, cfg.top_k, cfg.moe_intermediate_size),
            (384, 6, 2304)
        );
        assert_eq!(
            (cfg.q_lora_rank, cfg.index_num_heads, cfg.index_topk),
            (1280, 32, 512)
        );
        assert_eq!(cfg.compress_ratios.len(), 40);
        assert_eq!(cfg.engram_hash_heads, 24);
        assert_eq!(cfg.engram_layer_ids, [1, 14]);
    }

    #[test]
    fn config_drift_is_rejected() {
        for (field, value) in [
            ("hidden_size", serde_json::json!(4096)),
            ("num_hidden_layers", serde_json::json!(43)),
            ("n_routed_experts", serde_json::json!(256)),
            ("index_n_heads", serde_json::json!(64)),
            ("num_hash_layers", serde_json::json!(3)),
            ("kv_source_layer_ids", serde_json::json!([2, 8, 14])),
            ("index_source_layer_ids", serde_json::json!([2, 8, 14, 20])),
            ("candidate_source_layer_id", serde_json::json!(24)),
            ("engram_layer_ids", serde_json::json!([1])),
            ("engram_n_heads", serde_json::json!(4)),
        ] {
            let mut json = raw_json();
            json[field] = value;
            let raw: JsonDeepseekV41Config = serde_json::from_value(json).unwrap();
            assert!(
                DeepseekV41ModelCfg::from_raw(raw).is_err(),
                "{field} drift must be rejected"
            );
        }
        let mut json = raw_json();
        json["compress_ratios"][5] = serde_json::json!(1);
        let raw: JsonDeepseekV41Config = serde_json::from_value(json).unwrap();
        assert!(DeepseekV41ModelCfg::from_raw(raw).is_err());
        let mut truncated = spec();
        truncated.num_layers = Some(4);
        assert!(DeepseekV41ModelCfg::from_json(Path::new(CONFIG), &truncated).is_err());
    }

    #[test]
    fn config_layer_kinds_match_the_worklet_production_schedule() {
        let cfg = model_cfg();
        for layer in 0..40 {
            let kind = cfg.layer_kind(layer);
            assert_eq!(kind.attention, production_layer(layer), "layer {layer}");
            assert_eq!(kind.engram, [1, 14].contains(&layer), "layer {layer}");
        }
    }

    fn body_layers(plan: &[FoldPlan]) -> Vec<Vec<u32>> {
        plan.iter()
            .flat_map(|node| match node {
                FoldPlan::Body { layers, .. } => vec![layers.clone()],
                FoldPlan::Repeat { body, .. } => body_layers(body),
            })
            .collect()
    }

    #[test]
    fn layer_fold_keeps_order_and_never_merges_distinct_types() {
        let cfg = model_cfg();
        let tail: Vec<_> = (1..40).map(|l| (l, cfg.layer_kind(l))).collect();
        let fold = fold_layers(&tail);
        // Expansion reproduces the schedule exactly.
        let expanded: Vec<LayerKind> = fold.iter().flat_map(FoldPlan::kind_sequence).collect();
        let expected: Vec<LayerKind> = tail.iter().map(|&(_, kind)| kind).collect();
        assert_eq!(expanded, expected);
        // Every body stands only for layers of its own type.
        for node in &fold {
            fn check(node: &FoldPlan, cfg: &DeepseekV41ModelCfg) {
                match node {
                    FoldPlan::Body { kind, layers } => {
                        for &layer in layers {
                            assert_eq!(cfg.layer_kind(layer), *kind, "layer {layer}");
                        }
                    }
                    FoldPlan::Repeat { body, .. } => body.iter().for_each(|n| check(n, cfg)),
                }
            }
            check(node, &cfg);
        }
        // The expected shape: L1 | 2x[KV 2/8, 5x r2] | L14 | 5x r2 | L20 |
        // 4x[3x r1, consumer] | 3x r1.
        assert_eq!(
            body_layers(&fold),
            vec![
                vec![1],
                vec![2, 8],
                vec![3, 4, 5, 6, 7, 9, 10, 11, 12, 13],
                vec![14],
                vec![15, 16, 17, 18, 19],
                vec![20],
                vec![21, 22, 23, 25, 26, 27, 29, 30, 31, 33, 34, 35],
                vec![24, 28, 32, 36],
                vec![37, 38, 39],
            ]
        );
        assert!(matches!(&fold[1], FoldPlan::Repeat { n: 2, body } if body.len() == 2));
        assert!(matches!(&fold[5], FoldPlan::Repeat { n: 4, body } if body.len() == 2));
        assert!(matches!(&fold[6], FoldPlan::Repeat { n: 3, body } if body.len() == 1));
    }

    #[test]
    fn kv_cache_layout_reproduces_vllms_packed_groups() {
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let layout = kv_cache_layout(&model_cfg(), 4, 0);
        let part = |name: &str| {
            layout
                .parts
                .iter()
                .find(|part| part.name == name)
                .unwrap()
                .clone()
        };
        let padded = |name: &str| part(name).overhead.padded_bytes_per_entry.unwrap();
        // vLLM block of 128 tokens: 3 x (18432 + 8704) + (36864 + 16896)
        // = 135168 B per rank packs the groups; the MXFP8 stride alignment
        // lcm(528, 288, 512) = 50688 B rounds the block to 152064 B
        // (1188 B/token), replicated on 4 ranks.
        let (anchor, stride) = (135_168, 152_064);
        assert_eq!(layout.engine.fixed_device_bytes, 4 * stride);
        assert_eq!(
            padded("c2_kv") / 2 + padded("c2_indexer") / 2 + padded("c1_kv") + padded("c1_indexer"),
            4 * stride / 128
        );
        // Five SWA groups of eight layers (by the unaligned anchor), each
        // paying the aligned stride per 32-token block.
        assert_eq!(anchor / (32 * 528), 8);
        assert_eq!(padded("swa"), 4 * 5 * stride / 32);
        assert_eq!(part("swa").bytes_per_entry, 4 * 40 * 528);
        // Three compressor rings of 32 KiB share one block per request.
        assert_eq!(
            (
                part("compressor_ring").bytes_per_entry,
                padded("compressor_ring")
            ),
            (4 * 3 * 32_768, 4 * stride)
        );
        assert!(!part("swa").prefix_reusable && !part("compressor_ring").prefix_reusable);

        // The DSpark drafter's three SWA layers make 43: six SWA groups.
        let dspark = kv_cache_layout(&model_cfg(), 4, 3);
        let dspark_swa = dspark
            .parts
            .iter()
            .find(|part| part.name == "swa")
            .unwrap()
            .clone();
        assert_eq!(dspark_swa.bytes_per_entry, 4 * 43 * 528);
        assert_eq!(
            dspark_swa.overhead.padded_bytes_per_entry.unwrap(),
            4 * 6 * stride / 32
        );
        // TP4 + DSpark capture (fork 5629b26146, 1017 checkpoint): 566,723
        // blocks (80.26 GiB) per rank logged "GPU KV cache size: 40,746,855
        // tokens, Maximum concurrency for 131,072 tokens per request: 310.87x".
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * 2048),
            ..Default::default()
        };
        let accounting = KvAccounting::resolve(&dspark, options, 4 * 566_723 * stride).unwrap();
        let concurrency = accounting.concurrency_at(131_072);
        assert!(
            (concurrency / 310.87 - 1.0).abs() < 0.005,
            "{concurrency} vs 310.87"
        );
    }

    #[test]
    fn build_configs_threads_the_deployment_and_rejects_others() {
        let cfg = model_cfg();
        let configs = build_configs(&cfg, &parallel(), &uniform_demand()).unwrap();
        assert_eq!(configs.bodies.len(), 9);
        assert_eq!(
            configs.layer0.attention.layer.entry,
            DeepseekV41AttentionEntry::Layer0Pre
        );
        assert!(configs.layer0.engram.is_none());
        assert_eq!(
            configs.bodies.iter().filter(|b| b.engram.is_some()).count(),
            2
        );
        for body in configs.bodies.iter().chain([&configs.layer0]) {
            assert_eq!(body.attention.gpu_name, GPU_NAME);
            assert_eq!((body.attention.tp_size, body.ffn.ep_size), (4, 4));
            assert_eq!(body.ffn.folded_rank_position, 0);
            assert_eq!(body.ffn.expert_demand, uniform_demand());
        }
        assert_eq!(configs.head.vocab_size, 129_280);
        assert_eq!(configs.engram_prefetch.table_rows, ENGRAM_TABLE_ROWS_RANK0);
        // Three ratio-2 sources with their indexers and one ratio-1 source,
        // replicated on 4 ranks.
        assert_eq!(
            configs.kv_cache_layout.per_token_bytes(),
            (3 * (288 + 132) / 2 + 288 + 132) * 4
        );
        // Bounded replay is on by default, cut at the last KV source.
        let replay = configs.replay.as_ref().unwrap();
        assert_eq!(replay.rule.cut_layer, 20);
        assert_eq!(configs.bodies[replay.cut_body].layers, [20]);

        let resolved = resolve_configs(&configs);
        assert_eq!(resolved.head.lm_head.n.get(), 32_320);
        // Index pages: 64 keys at ratio 2 (production) and ratio 1 (fallback).
        for body in &resolved.bodies {
            if let Some(indexer) = &body.attention.indexer {
                assert_eq!(indexer.page_block_size, 64, "layers {:?}", body.layers);
            }
        }
        assert_eq!(
            resolved.bodies[0].engram.as_ref().unwrap().wkv.k.get(),
            6144
        );

        // No GPU pin; only a GPU vLLM's FlashInfer all-reduce has no budget for.
        let mut b300 = parallel();
        b300.gpu_name = "NVIDIA B300".into();
        assert!(build_configs(&cfg, &b300, &uniform_demand()).is_ok());
        let mut a100 = parallel();
        a100.gpu_name = "NVIDIA A100".into();
        assert!(build_configs(&cfg, &a100, &uniform_demand()).is_err());
        let mut ep8 = parallel();
        ep8.ep_size = 8;
        assert!(build_configs(&cfg, &ep8, &uniform_demand()).is_err());
        let narrow = ExpertDemand::Popularity {
            layerwise_global_ppm: vec![vec![1_000_000 / 256; 256]],
        };
        assert!(build_configs(&cfg, &parallel(), &narrow).is_err());
    }

    /// The forward without the bounded-replay boundary (its `write_kv`
    /// launches are extra; `replay_boundary_runs_only_on_replay_steps`).
    fn built_tree() -> CostTree {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let configs =
            build_configs(&model_cfg(), &no_replay_parallel(), &uniform_demand()).unwrap();
        build("unified".into(), resolve_configs(&configs), &bridge)
            .unwrap()
            .cost_tree()
    }

    /// How many times each slot runs per iteration (the product of enclosing
    /// `Scale` factors).
    fn slot_multiplicity(tree: &CostTree) -> Vec<u32> {
        fn walk(node: &CostNode, factor: u32, out: &mut Vec<u32>) {
            match node {
                CostNode::Leaf(slot) => out[*slot] = factor,
                CostNode::Sum(children)
                | CostNode::Max { children, .. }
                | CostNode::Parallel { children, .. } => {
                    children.iter().for_each(|c| walk(c, factor, out))
                }
                CostNode::Scale { n, child } => walk(child, factor * n, out),
                CostNode::Labeled { child, .. } => walk(child, factor, out),
            }
        }
        let mut out = vec![0; tree.slots.len()];
        walk(&tree.root, 1, &mut out);
        out
    }

    /// The folded tree launches exactly what the unfolded L3 iteration test
    /// (`worklet/deepseek_v41_iteration_tests.rs`) counts.
    #[test]
    fn folded_iteration_has_the_captured_launch_counts() {
        let tree = built_tree();
        let times = slot_multiplicity(&tree);
        assert!(times.iter().all(|&t| t > 0), "every slot is reachable");
        let serial = format!(".{SERIAL_COPY_SUFFIX}");
        let launches: Vec<_> = tree
            .slots
            .iter()
            .zip(&times)
            .filter(|(s, _)| !s.name.ends_with(&serial) && !s.name.contains(".mhc_overlap."))
            .collect();
        let count = |kind: &str| -> u32 {
            launches
                .iter()
                .filter(|(s, _)| s.kind == kind)
                .map(|(_, &t)| t)
                .sum()
        };
        let named = |suffix: &str| -> u32 {
            launches
                .iter()
                .filter(|(s, _)| s.name.ends_with(suffix))
                .map(|(_, &t)| t)
                .sum()
        };
        assert_eq!(count("mhc_fused_post_pre_rms_norm"), 77);
        assert_eq!(count("all_reduce_fusion"), 81);
        assert_eq!(count("dsa_paged_mqa_logits_decode"), 8);
        assert_eq!(count("dsa_mqa_logits_prefill"), 8);
        assert_eq!(named(".decode_topk"), 8);
        assert_eq!(named(".prefill_topk"), 8);
        assert_eq!(named("compressor.kv_score_proj"), 4);
        assert_eq!(named("compressor.save_compress_norm"), 4);
        assert_eq!(named("compressor.nvfp4_insert"), 4);
        assert_eq!(count("engram_lookup"), 2);
        assert_eq!(count("q_pad_kv_rope_mxfp8_insert"), 40);
        assert_eq!(named("mega_attn.decode"), 40);
        assert_eq!(named("mega_attn.prefill"), 40);
        // TP4 leaves 16 live heads: every compressed layer (2-39) has the
        // swap-AB decode leaf, the two ratio-0 layers do not.
        assert_eq!(named("mega_attn.decode_swapab"), 38);
        assert_eq!(count("nvfp4_fused_moe"), 40);
        assert_eq!(count("batched_gemm"), 40);
        assert_eq!(count("all_reduce"), 3);

        let n = |s: &LeafDesc| s.kernel_config["n"]["value"].as_u64().unwrap();
        let mut fp32 = BTreeMap::<u64, u32>::new();
        for (slot, &t) in launches
            .iter()
            .filter(|(s, _)| s.kind == "gemm_fp32_output")
        {
            *fp32.entry(n(slot)).or_default() += t;
        }
        assert_eq!(fp32, BTreeMap::from([(384, 40), (512, 1), (1024, 3)]));

        let mut mxfp8 = BTreeMap::<(u64, u64), u32>::new();
        for (slot, &t) in launches
            .iter()
            .filter(|(s, _)| s.kind == "single_gemm" && s.kernel_config["dtype"] == "mxfp8_e4m3")
        {
            let k = slot.kernel_config["k"]["value"].as_u64().unwrap();
            *mxfp8.entry((k, n(slot))).or_default() += t;
        }
        assert_eq!(
            mxfp8,
            BTreeMap::from([
                ((5120, 1792), 40),
                ((1280, 8192), 40),
                ((2048, 5120), 40),
                ((576, 5120), 40),
                ((5120, 1152), 40),
                ((1280, 4096), 8),
                ((6144, 25600), 2),
            ])
        );
        let lm_head: Vec<_> = launches
            .iter()
            .filter(|(s, _)| s.kind == "single_gemm" && s.kernel_config["dtype"] == "bf16")
            .collect();
        assert_eq!(lm_head.len(), 1);
        assert_eq!(*lm_head[0].1, 1);
        assert_eq!(n(lm_head[0].0), 32_320);
    }

    #[test]
    fn engram_lookups_are_minted_after_the_layer0_main_path() {
        let tree = built_tree();
        let position = |needle: &str| {
            tree.slots
                .iter()
                .position(|s| s.name.contains(needle))
                .unwrap_or_else(|| panic!("no slot named {needle}"))
        };
        let last_layer0 = tree
            .slots
            .iter()
            .rposition(|s| s.name.starts_with("unified.layer0."))
            .unwrap();
        assert!(position("engram_prefetch.layer1.engram_lookup") > last_layer0);
        assert!(
            position("engram_prefetch.layer14.engram_lookup") < position("unified.layer1.engram")
        );
        assert!(position("unified.prologue.engram_hash") < position("unified.layer0.attn"));
    }

    fn group(prefill: Vec<(u32, u32)>, decode: Vec<u32>) -> ArchGroupInput {
        let prefill_tokens = prefill.iter().map(|&(_, a)| a).sum::<u32>();
        let decode_tokens = decode.len() as u32;
        ArchGroupInput {
            batch_tokens: prefill_tokens + decode_tokens,
            prefill_tokens,
            decode_tokens,
            prefill_chunk_pairs: prefill,
            total_kv_len: decode.iter().sum(),
            decode_kv_lens: decode,
        }
    }

    #[test]
    fn input_pads_to_the_graph_size_and_gates_the_aux_stream() {
        let normalize = |prefill, decode| normalize_input(&one_group(prefill, decode), None);
        let decode = normalize(vec![], vec![1000; 48]).unwrap();
        assert_eq!(decode.mode, GraphMode::Full);
        assert_eq!((decode.full.rows, decode.logits_rows), (48, 48));
        assert!(decode.full.attention.aux_stream_live && decode.full.attention.full_graph);
        assert!(!decode.full.attention.mhc_overlap);
        // The decode segment sees each row's resident KV.
        assert_eq!(decode.full.attention.decode_kv_lens, vec![1000; 48]);

        let mixed = normalize(vec![(512, 126)], vec![900; 48]).unwrap();
        assert_eq!(mixed.mode, GraphMode::Piecewise);
        assert_eq!((mixed.full.rows, mixed.logits_rows), (176, 49));
        assert!(!mixed.full.attention.aux_stream_live && !mixed.full.attention.full_graph);
        assert_eq!(
            mixed.full.attention.prefill_query_context_pairs,
            [(126, 638)]
        );

        // 65 decodes exceed max_num_seqs: no FULL graph holds them.
        let big_decode = normalize(vec![], vec![10; 65]).unwrap();
        assert_eq!(big_decode.mode, GraphMode::Piecewise);
        assert_eq!(big_decode.full.rows, 72);
        assert!(!big_decode.full.attention.aux_stream_live);

        let eager = normalize(vec![(0, 2049)], vec![]).unwrap();
        assert_eq!((eager.mode, eager.full.rows), (GraphMode::Eager, 2049));

        assert!(normalize_input(
            &UnifiedArchInput {
                redistributed_prefix_tokens: Vec::new(),
                groups: vec![ArchGroupInput::default(), ArchGroupInput::default()],
                tokens_per_source_rank: vec![],
                back_pass: None,
            },
            None,
        )
        .is_err());
    }

    #[test]
    fn full_decode_graphs_are_keyed_by_request_count() {
        // Server log `decode_cudagraph_capture_request_sizes` (TP4 + DSpark).
        assert_eq!(
            graphs(&[6]).decode_request_sizes(6),
            [
                1, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20, 22, 23, 24, 26, 27, 28,
                30, 31, 32, 34, 35, 36, 38, 39, 40, 42, 43, 46, 48, 51, 54, 56, 59, 62, 64
            ]
        );
        let plain = graphs(&[1]);
        assert_eq!(
            plain.decode_request_sizes(1),
            [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64]
        );
        assert_eq!(plain.full_decode_requests(65, 1), None);
        assert_eq!(plain.full_decode_requests(0, 1), None);
        assert_eq!(plain.full_decode_requests(5, 1), Some(8));

        let spec = graphs(&[6]);
        // A verify batch of 5 requests x 6 rows replays the 6-request graph.
        assert_eq!(spec.step_graph(&[6; 5], 6), (GraphMode::Full, 36));
        // A clipped request breaks uniformity: PIECEWISE by tokens.
        assert_eq!(spec.step_graph(&[6, 6, 4], 6), (GraphMode::Piecewise, 16));
        assert_eq!(plain.step_graph(&[1; 3], 1), (GraphMode::Full, 4));
        assert_eq!(plain.step_graph(&[2049], 1), (GraphMode::Eager, 2049));

        // The sizes follow the configured list: every 128 up to 8192 (the
        // alignment pack's chunk-8192 capture) makes 8192 tokens PIECEWISE,
        // and max_num_seqs bounds the FULL graphs.
        let wide: Vec<u32> = (1..=64).map(|i| i * 128).collect();
        let wide = DeepseekV41CudaGraphs::new(&wide, 64, &[1, 6]);
        assert_eq!(wide.max_tokens(), 8192);
        assert_eq!(wide.step_graph(&[8000], 1), (GraphMode::Piecewise, 8064));
        // One request-count list serves every query length (`config/vllm.py`).
        assert_eq!(wide.decode_request_sizes(1), [22, 43, 64]);
        assert_eq!(wide.full_decode_requests(3, 6), Some(22));
        assert_eq!(wide.decode_request_sizes(6), [22, 43, 64]);
        let narrow =
            DeepseekV41CudaGraphs::new(&vllm_default_cudagraph_capture_sizes(2048), 16, &[1]);
        assert_eq!(narrow.full_decode_requests(17, 1), None);
        assert_eq!(narrow.full_decode_requests(9, 1), Some(16));
        // Nothing captured: every step runs eager.
        let eager = DeepseekV41CudaGraphs::new(&[], 64, &[1]);
        assert_eq!(eager.step_graph(&[1; 8], 1), (GraphMode::Eager, 8));
    }

    #[test]
    fn replay_graphs_step_by_the_window_up_to_the_bound() {
        let default = graphs(&[1]);
        assert_eq!(default.replay_rows(1, 128), 128);
        assert_eq!(default.replay_rows(264, 128), 384);
        assert_eq!(default.replay_rows(2048, 128), 2048);
        assert_eq!(default.replay_rows(2049, 128), 2049);
        // Past 2048 the steps widen to 1/8 of the power-of-two interval
        // (256 in [2048, 4096)); the bound is max_num_seqs x window = 8192.
        let wide: Vec<u32> = (1..=64).map(|i| i * 128).collect();
        let wide = DeepseekV41CudaGraphs::new(&wide, 64, &[1]);
        assert_eq!(wide.replay_rows(2049, 128), 2304);
        assert_eq!(wide.replay_rows(4097, 128), 4608);
        assert_eq!(wide.replay_rows(8192, 128), 8192);
        assert_eq!(wide.replay_rows(8193, 128), 8193);
    }

    #[test]
    fn verify_rows_flatten_and_small_full_graphs_take_the_mhc_overlap() {
        let step = DeepseekV41Step {
            prefill: vec![],
            decode: vec![(6, 106), (6, 10)],
        };
        let input = normalize_step(&graphs(&[6]), &step, 6, 12, None, None);
        assert_eq!((input.mode, input.full.rows), (GraphMode::Full, 12));
        assert_eq!(
            input.full.attention.decode_kv_lens,
            [100, 101, 102, 103, 104, 105, 4, 5, 6, 7, 8, 9]
        );
        assert!(input.full.attention.mhc_overlap && input.full.attention.aux_stream_live);
        // 3 requests pad to the 3-request graph, 18 rows: past the overlap.
        let three = DeepseekV41Step {
            prefill: vec![],
            decode: vec![(6, 50); 3],
        };
        let input = normalize_step(&graphs(&[6]), &three, 6, 18, None, None);
        assert_eq!(input.full.rows, 18);
        assert!(!input.full.attention.mhc_overlap);
        // PIECEWISE steps never take it.
        let mixed = normalize_input(&one_group(vec![(0, 4)], vec![9; 4]), None).unwrap();
        assert_eq!((mixed.mode, mixed.full.rows), (GraphMode::Piecewise, 8));
        assert!(!mixed.full.attention.mhc_overlap);
        let small = normalize_input(&one_group(vec![], vec![9; 16]), None).unwrap();
        assert!(small.full.attention.mhc_overlap);
    }

    /// `max_model_len` defaults to the checkpoint's 1M positions, refuses more,
    /// and bounds each prefill request's context.
    #[test]
    fn max_model_len_defaults_to_the_positions_and_bounds_requests() {
        let cfg = model_cfg();
        assert_eq!(cfg.max_position_embeddings, 1_048_576);
        let default = resolve_max_model_len(None, cfg.max_position_embeddings).unwrap();
        assert_eq!(default, 1_048_576);
        assert_eq!(
            resolve_max_model_len(Some(131_072), cfg.max_position_embeddings).unwrap(),
            131_072
        );
        for bad in [0, 1_048_577] {
            assert!(resolve_max_model_len(Some(bad), cfg.max_position_embeddings).is_err());
            let over = DeepseekV41VllmParallel {
                max_model_len: bad,
                ..parallel()
            };
            assert!(build_configs(&cfg, &over, &uniform_demand()).is_err());
        }
        // The resolved value reaches every attention config.
        let full = DeepseekV41VllmParallel {
            max_model_len: default,
            ..parallel()
        };
        let configs = build_configs(&cfg, &full, &uniform_demand()).unwrap();
        assert!(std::iter::once(&configs.layer0)
            .chain(&configs.bodies)
            .all(|body| body.attention.max_model_len == default));

        // A request whose context is exactly max_model_len is served; one
        // token more is refused.
        let last_chunk = one_group(vec![(default - 2048, 2048)], vec![]);
        assert!(DeepseekV41Step::from_unified(&last_chunk, default).is_ok());
        let past = one_group(vec![(default - 2047, 2048)], vec![]);
        let error = DeepseekV41Step::from_unified(&past, default).err().unwrap();
        assert!(error.contains("max_model_len 1048576"), "{error}");
        // The capture's pin refuses what the default serves.
        assert!(DeepseekV41Step::from_unified(&last_chunk, CAPTURED_MAX_MODEL_LEN).is_err());
    }

    fn no_replay_parallel() -> DeepseekV41VllmParallel {
        DeepseekV41VllmParallel {
            decoder_swa_bounded_replay: false,
            ..parallel()
        }
    }

    fn one_group(prefill: Vec<(u32, u32)>, decode: Vec<u32>) -> UnifiedArchInput {
        UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![group(prefill, decode)],
            tokens_per_source_rank: vec![],
            back_pass: None,
        }
    }

    fn normalize_input(
        batch: &UnifiedArchInput,
        replay: Option<&BoundedReplay>,
    ) -> std::result::Result<NormalizedInput, String> {
        let step = DeepseekV41Step::from_unified(batch, CAPTURED_MAX_MODEL_LEN)?;
        Ok(normalize_step(
            &graphs(&[1]),
            &step,
            1,
            step.request_count(),
            replay,
            None,
        ))
    }

    fn graphs(decode_query_lens: &[u32]) -> DeepseekV41CudaGraphs {
        DeepseekV41CudaGraphs::new(
            &vllm_default_cudagraph_capture_sizes(2048),
            MAX_NUM_SEQS,
            decode_query_lens,
        )
    }

    #[test]
    fn bounded_replay_cuts_at_the_last_kv_source_and_splits_no_body() {
        let cfg = model_cfg();
        let off = build_configs(&cfg, &no_replay_parallel(), &uniform_demand()).unwrap();
        assert!(off.replay.is_none());
        assert!(off.late_bodies.iter().all(|&late| !late));

        let on = build_configs(&cfg, &parallel(), &uniform_demand()).unwrap();
        assert_eq!(
            on.replay.as_ref().unwrap().rule,
            BoundedReplay {
                cut_layer: 20,
                window: 128,
                trim_threshold: 768,
            }
        );
        // Same bodies and plan: the flag only adds the boundary and picks inputs.
        assert_eq!(on.plan, off.plan);
        let late: Vec<_> = on
            .bodies
            .iter()
            .zip(&on.late_bodies)
            .filter(|(_, &late)| late)
            .map(|(body, _)| body.layers.clone())
            .collect();
        assert_eq!(
            late,
            vec![
                vec![20],
                vec![21, 22, 23, 25, 26, 27, 29, 30, 31, 33, 34, 35],
                vec![24, 28, 32, 36],
                vec![37, 38, 39],
            ]
        );
    }

    #[test]
    fn bounded_replay_follows_the_fork_preconditions() {
        let replay = BoundedReplay::from_model(&model_cfg()).unwrap();
        assert!(replay.is_late(&[19, 20]).is_err());
        assert_eq!(replay.is_late(&[20, 39]).ok(), Some(true));
        assert_eq!(replay.is_late(&[1, 19]).ok(), Some(false));

        let mut engram = model_cfg();
        engram.engram_layer_ids.push(30);
        assert!(BoundedReplay::from_model(&engram).is_err());
        let mut no_sources = model_cfg();
        no_sources.kv_source_layer_ids.clear();
        assert!(BoundedReplay::from_model(&no_sources).is_err());
        let mut compressing_cut = model_cfg();
        compressing_cut.compress_ratios[20] = 2;
        assert!(BoundedReplay::from_model(&compressing_cut).is_err());
        let mut last = model_cfg();
        last.kv_source_layer_ids.push(39);
        assert!(BoundedReplay::from_model(&last).is_err());
        // A later last source moves the cut with it.
        let mut later = model_cfg();
        later.kv_source_layer_ids.push(24);
        assert_eq!(BoundedReplay::from_model(&later).unwrap().cut_layer, 24);
    }

    #[test]
    fn replay_trims_eager_and_large_piecewise_steps_only() {
        let rule = BoundedReplay::from_model(&model_cfg()).unwrap();
        let reduce = |prefill, decode| normalize_input(&one_group(prefill, decode), Some(&rule));

        // A full 2048-token chunk: PIECEWISE 2048 >= 768 -> 128 replay rows.
        let cold = reduce(vec![(0, 2048)], vec![]).unwrap();
        assert_eq!((cold.mode, cold.full.rows), (GraphMode::Piecewise, 2048));
        let late = cold.replay.as_ref().unwrap();
        assert_eq!(late.rows, 128);
        assert_eq!(late.attention.prefill_query_context_pairs, [(128, 2048)]);
        assert!(!late.attention.aux_stream_live && !late.attention.mhc_overlap);

        // Mixed at 2048 rows: 45 decodes + 128 + 91 = 264 kept -> 384 rows.
        let mixed = reduce(vec![(0, 1912), (4005, 91)], vec![300; 45]).unwrap();
        let late = mixed.replay.as_ref().unwrap();
        assert_eq!((mixed.full.rows, late.rows), (2048, 384));
        assert_eq!(
            late.attention.prefill_query_context_pairs,
            [(128, 1912), (91, 4096)]
        );
        assert_eq!(late.attention.decode_kv_lens, vec![300; 45]);

        // Forced at the threshold even with nothing to trim: 768 rows of
        // decodes and short chunks keep every row (768 -> 768).
        let forced = reduce(vec![(0, 100); 7], vec![50; 68]).unwrap();
        assert_eq!(forced.full.rows, 768);
        assert_eq!(forced.replay.as_ref().unwrap().rows, 768);

        // Under the threshold the whole batch runs.
        assert!(reduce(vec![(0, 700)], vec![]).unwrap().replay.is_none());
        // FULL decode graphs never replay.
        assert!(reduce(vec![], vec![1000; 48]).unwrap().replay.is_none());

        // Eager steps replay only when a prefilling request exceeds the window.
        let eager = reduce(vec![(0, 4096)], vec![]).unwrap();
        assert_eq!(eager.mode, GraphMode::Eager);
        assert_eq!(eager.replay.as_ref().unwrap().rows, 128);
        let short = reduce(vec![(0, 100); 21], vec![]).unwrap();
        assert_eq!(short.mode, GraphMode::Eager);
        assert!(short.replay.is_none());
        // A replay batch past the replay graphs runs eager at its size.
        let many = reduce(vec![(0, 200); 17], vec![]).unwrap();
        assert_eq!(many.replay.as_ref().unwrap().rows, 17 * 128);
    }

    #[test]
    fn replay_boundary_runs_only_on_replay_steps() {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let build_model = |parallel: &DeepseekV41VllmParallel| {
            let configs = build_configs(&model_cfg(), parallel, &uniform_demand()).unwrap();
            build("unified".into(), resolve_configs(&configs), &bridge).unwrap()
        };
        let (off, on) = (build_model(&no_replay_parallel()), build_model(&parallel()));
        // write_kv attention + gather + scatter.
        let names: Vec<String> = on
            .cost_tree()
            .slots
            .iter()
            .map(|slot| slot.name.clone())
            .collect();
        assert!(names.iter().any(|n| n == "unified.replay.gather"));
        assert!(names.iter().any(|n| n == "unified.replay.scatter"));
        assert!(names
            .iter()
            .any(|n| n.starts_with("unified.layer20.write_kv.")));
        assert!(on.n_slots > off.n_slots);
        assert!(off
            .cost_tree()
            .slots
            .iter()
            .all(|slot| !slot.name.contains("replay") && !slot.name.contains("write_kv")));
    }

    #[test]
    fn piecewise_rows_follow_the_capture_sizes() {
        let default = graphs(&[1]);
        assert_eq!(
            vllm_default_cudagraph_capture_sizes(2048).len(),
            147,
            "the logged prefill_cudagraph_capture_token_sizes"
        );
        let sizes = [
            (1, Some(1)),
            (3, Some(4)),
            (5, Some(8)),
            (48, Some(48)),
            (49, Some(56)),
            (174, Some(176)),
            (257, Some(272)),
            (2048, Some(2048)),
            (2049, None),
        ];
        for (tokens, rows) in sizes {
            assert_eq!(default.piecewise_rows(tokens), rows, "{tokens}");
        }
    }
}
