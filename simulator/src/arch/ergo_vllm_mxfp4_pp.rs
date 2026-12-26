//! Amazon Ergo MXFP4 (`ErgoForCausalLM`, 64 layers: 1 dense + 47 SWA-512 MoE
//! + 16 Global NoPE MoE) under pure pipeline parallelism (`PP`, `TP=1, EP=1`),
//! aligned to vLLM on B200.
//!
//! Each pipeline stage is one GPU running a contiguous range of decoder layers
//! at `TP=1, EP=1`: all 64 Q / 8 KV attention heads and all 256 routed experts
//! are local to that GPU, so a stage builds no TP or EP collectives. Between
//! stages vLLM sends `IntermediateTensors` carrying `hidden_states` and
//! `residual` in BF16 (`2 * 8192 * 2 = 32,768 B/tok`).
//!
//! Under `PP8` (`64 / 8 = 8` layers/stage):
//! - Stage 0 (`layers 0..8`): `embed_lookup` + `l0_in_norm` + 1 SWA-512 dense
//!   layer + 5 SWA-512 MoE layers + 2 Global NoPE MoE layers (~72.8 GiB weights).
//! - Stages 1..6 (`layers 8..56`): 6 SWA-512 MoE + 2 Global NoPE MoE layers
//!   each (~77.4 GiB weights).
//! - Stage 7 (`layers 56..64`): 6 SWA-512 MoE + 2 Global NoPE MoE layers +
//!   `lm_head` + `sample` (~81.4 GiB weights).
//!
//! Every stage in `PP8` owns exactly 2 Global FP8 layers (`4,096 B/tok`) and
//! 6 SWA-512 BF16 layers (`24,576 B/tok`), with Pool 0 page geometry
//! `block_tokens = 32` and `fixed_device_bytes = 256 KiB`.

use std::sync::Arc;

use crate::arch::contract::{split_short_appends, IterwiseUnifiedModel, UnifiedArchInput};
use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::{
    graph_padded, ErgoBackends, ErgoModelCfg, DEFAULT_FUSED_AG_MIN_ROWS, DEFAULT_FUSED_RS_MIN_ROWS,
    KV_BLOCK_TOKENS, POOL0_NULL_BLOCK_BYTES_PER_GPU,
};
use crate::arch::glm52_vllm_nvfp4_pp_dsa_moe::{eval_compiled, pp_indices};
use crate::arch::kv_layout::{
    EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision, PipelineKvShares,
};
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, RmsNormKernel,
    RmsNormKernelConfig, RmsNormKernelInput, SingleGemmKernel, SingleGemmKernelConfig,
    SingleGemmKernelInput,
};
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, Probe, SlotInput,
};
use crate::worklet::{
    ErgoAttnTpWorklet, ErgoAttnTpWorkletConfig, ErgoAttnTpWorkletInput, ErgoDenseMlpTpWorklet,
    ErgoDenseMlpTpWorkletConfig, ErgoDenseMlpTpWorkletInput, ErgoMegaMoeEpWorklet,
    ErgoMegaMoeEpWorkletConfig, ErgoMegaMoeEpWorkletInput,
};

const ARCH_KIND: &str = "ergo_vllm_mxfp4_pp";

fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

fn atomic<K, C, F>(
    prefix: &str,
    suffix: &str,
    cfg: C,
    build: F,
    bridge: &PerfApiBridge,
) -> std::result::Result<Op<K>, BuildError>
where
    K: Probe,
    F: FnOnce(String, C, &PerfApiBridge) -> std::result::Result<K, BuildError>,
{
    let name = format!("{prefix}.{suffix}");
    Ok(Op::new(name.clone(), Arc::new(build(name, cfg, bridge)?)))
}

fn push<K>(op: &Op<K>, input: K::Input, zero: bool, ev: &mut Evaluator)
where
    K: Probe,
    K::Input: Clone + Into<SlotInput>,
{
    let metrics = if zero {
        LeafMetrics::ZERO
    } else {
        op.kernel.eval(&input)
    };
    ev.push(metrics, || input.clone().into());
}

/// Parallelism and runtime knobs for Ergo pure-PP (`TP=1, EP=1` per stage).
#[derive(Clone, Debug)]
pub struct ErgoPpParallel {
    pub pp_size: u16,
    pub gpu_name: String,
    pub max_model_len: u32,
    pub max_batch_tokens: u32,
    pub cudagraph_capture_sizes: Vec<u32>,
    pub backends: ErgoBackends,
}

/// Exact layer breakdown of one Ergo pipeline stage `[start, end)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ErgoStageLayerCounts {
    /// SWA-512 dense layers (layer 0 when `num_dense_blocks == 1`).
    pub dense_swa: u32,
    /// Global NoPE dense layers (0 for standard Ergo).
    pub dense_global: u32,
    /// SWA-512 MoE layers.
    pub swa_moe: u32,
    /// Global NoPE MoE layers.
    pub global_moe: u32,
}

impl ErgoStageLayerCounts {
    pub fn of(layers: (u32, u32), model: &ErgoModelCfg) -> Self {
        let mut out = Self::default();
        let every = model.global_attention_every_n_layers.max(1);
        for layer in layers.0..layers.1 {
            let is_global = (layer + 1) % every == 0;
            let is_dense = layer < model.num_dense_blocks;
            match (is_dense, is_global) {
                (true, false) => out.dense_swa += 1,
                (true, true) => out.dense_global += 1,
                (false, false) => out.swa_moe += 1,
                (false, true) => out.global_moe += 1,
            }
        }
        out
    }

    pub fn swa_layers(&self) -> u32 {
        self.dense_swa + self.swa_moe
    }

    pub fn global_layers(&self) -> u32 {
        self.dense_global + self.global_moe
    }

    pub fn moe_layers(&self) -> u32 {
        self.swa_moe + self.global_moe
    }

    pub fn total_layers(&self) -> u32 {
        self.dense_swa + self.dense_global + self.swa_moe + self.global_moe
    }
}

/// Per-stage weight footprint (bytes) on a single `TP=1, EP=1` GPU.
pub fn stage_weight_bytes(
    model: &ErgoModelCfg,
    counts: ErgoStageLayerCounts,
    has_embed: bool,
    has_lm_head: bool,
) -> u64 {
    let h = u64::from(model.hidden_size);
    let qkv_o = u64::from(2 * model.num_attention_heads + 2 * model.num_key_value_heads)
        * u64::from(model.head_dim)
        * h
        * 2; // BF16
    let dense_mlp = 2 * u64::from(model.first_dense_intermediate_size) * h * 2; // BF16 ReLU² (up + down)
                                                                                // MXFP4 routed experts (all 256 local at EP=1): 0.5 B/elem + 1/32 E8M0 scale = 9/16 B/elem.
    let mxfp4_elems = u64::from(model.num_experts) * 2 * u64::from(model.moe_intermediate_size) * h;
    let mxfp4_bytes = mxfp4_elems * 9 / 16;
    let shared_bf16 = 2 * u64::from(model.shared_intermediate_size) * h * 2;
    let router_bf16 = u64::from(model.num_experts) * h * 2;
    let dense_layers = u64::from(counts.dense_swa + counts.dense_global) * (qkv_o + dense_mlp);
    let moe_layers =
        u64::from(counts.moe_layers()) * (qkv_o + mxfp4_bytes + shared_bf16 + router_bf16);
    let embed = if has_embed {
        u64::from(model.vocab_size) * h * 2
    } else {
        0
    };
    let lm_head = if has_lm_head {
        u64::from(model.vocab_size) * h * 2
    } else {
        0
    };
    embed + dense_layers + moe_layers + lm_head
}

/// Pool 0 KV cache layout for one Ergo PP stage (`TP=1`, 32-token blocks,
/// 1 Pool 0 null block = `256 KiB/GPU`).
pub fn stage_kv_cache_layout(model: &ErgoModelCfg, counts: ErgoStageLayerCounts) -> KvCacheLayout {
    let global_bpt = u64::from(counts.global_layers())
        * 2
        * u64::from(model.num_key_value_heads)
        * u64::from(model.head_dim); // FP8 = 1 B/elem
    let swa_bpt = u64::from(counts.swa_layers())
        * 2
        * u64::from(model.num_key_value_heads)
        * u64::from(model.head_dim)
        * 2; // BF16 = 2 B/elem

    let mut layout = KvCacheLayout::new();
    if global_bpt > 0 {
        layout = layout.with_part(
            KvCachePart::per_token("target_global", global_bpt, KvPrecision::FP8_E4M3).sharded(1),
        );
    }
    if swa_bpt > 0 {
        layout = layout.with_part(
            KvCachePart::sliding_window(
                "target_swa",
                model.local_attention_window,
                swa_bpt,
                KvPrecision::BF16,
            )
            .sharded(1),
        );
    }
    layout.with_engine(EngineOverhead {
        block_tokens: Some(KV_BLOCK_TOKENS),
        fixed_device_bytes: POOL0_NULL_BLOCK_BYTES_PER_GPU,
    })
}

#[derive(Clone, Debug)]
struct PpStep {
    num_tokens: u32,
    decode_kv_lens: Vec<u32>,
    prefill_chunks: Vec<(u32, u32)>,
    logits_rows: u32,
}

fn normalize_pp(
    input: &UnifiedArchInput,
    max_model_len: u32,
    cudagraph_capture_sizes: &[u32],
) -> std::result::Result<PpStep, String> {
    if input.groups.len() != 1 {
        return Err(format!(
            "ergo_vllm_mxfp4_pp expects 1 DP group, got {}",
            input.groups.len()
        ));
    }
    let group = &input.groups[0];
    let mut prefill_tokens = 0u32;
    for &(prefix, append) in &group.prefill_chunk_pairs {
        if append == 0 {
            return Err("a prefill chunk appends no tokens".into());
        }
        let context = prefix + append;
        if context > max_model_len {
            return Err(format!("prefill context {context} exceeds max_model_len"));
        }
        prefill_tokens += append;
    }
    for &kv_len in &group.decode_kv_lens {
        if kv_len == 0 || kv_len > max_model_len {
            return Err(format!("decode context {kv_len} out of range"));
        }
    }
    let (prefill_chunks, short_appends) = split_short_appends(&group.prefill_chunk_pairs);
    let mut decode_kv_lens = Vec::with_capacity(group.decode_kv_lens.len() + short_appends.len());
    decode_kv_lens.extend_from_slice(&group.decode_kv_lens);
    decode_kv_lens.extend(short_appends);
    let decode_rows = group.decode_kv_lens.len() as u32;
    let raw_tokens = prefill_tokens + decode_rows;
    if raw_tokens != group.batch_tokens {
        return Err(format!(
            "batch_tokens {} != prefill+decode rows {raw_tokens}",
            group.batch_tokens
        ));
    }
    if raw_tokens == 0 {
        return Err("an iteration must carry at least one token".into());
    }
    let num_tokens = graph_padded(cudagraph_capture_sizes, raw_tokens);
    let logits_rows = decode_rows + group.prefill_chunk_pairs.len() as u32;
    Ok(PpStep {
        num_tokens,
        decode_kv_lens,
        prefill_chunks,
        logits_rows,
    })
}

/// One pipeline stage of Ergo MXFP4 (`TP=1, EP=1`, 1 GPU).
pub struct ErgoVllmMxfp4PpStageModel {
    name: String,
    stage_index: usize,
    layers: (u32, u32),
    counts: ErgoStageLayerCounts,
    max_model_len: u32,
    cudagraph_capture_sizes: Vec<u32>,
    // Stage 0 prologue
    embed_lookup: Option<Op<ElementwiseKernel>>,
    l0_in_norm: Option<Op<RmsNormKernel>>,
    // Dense layers (typically layer 0 on stage 0)
    dense_swa_attn: Option<ErgoAttnTpWorklet>,
    dense_global_attn: Option<ErgoAttnTpWorklet>,
    dense_mlp: Option<ErgoDenseMlpTpWorklet>,
    // MoE layers
    swa_moe_attn: Option<ErgoAttnTpWorklet>,
    swa_moe_ffn: Option<ErgoMegaMoeEpWorklet>,
    global_moe_attn: Option<ErgoAttnTpWorklet>,
    global_moe_ffn: Option<ErgoMegaMoeEpWorklet>,
    // Last stage epilogue
    lm_head: Option<Op<SingleGemmKernel>>,
    sample: Option<Op<ElementwiseKernel>>,
    // Cached cost tree & KV layout
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
    kv_cache_layout: KvCacheLayout,
}

impl ErgoVllmMxfp4PpStageModel {
    pub fn stage_index(&self) -> usize {
        self.stage_index
    }

    pub fn layers(&self) -> (u32, u32) {
        self.layers
    }

    pub fn counts(&self) -> ErgoStageLayerCounts {
        self.counts
    }

    fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        let mut ch = Vec::new();
        if let (Some(emb), Some(norm)) = (&self.embed_lookup, &self.l0_in_norm) {
            ch.push(CostNode::Labeled {
                label: "prologue".to_string(),
                child: Box::new(CostNode::Sum(vec![emb.compile(b), norm.compile(b)])),
            });
        }
        if self.counts.dense_swa > 0 {
            let attn = self.dense_swa_attn.as_ref().unwrap().compile(b);
            let mlp = self.dense_mlp.as_ref().unwrap().compile(b);
            let body = CostNode::Sum(vec![attn, mlp]);
            ch.push(CostNode::Labeled {
                label: format!(
                    "dense_swa [x{} SWA-512 + Dense ReLU2 MLP]",
                    self.counts.dense_swa
                ),
                child: Box::new(if self.counts.dense_swa == 1 {
                    body
                } else {
                    CostNode::Scale {
                        n: self.counts.dense_swa,
                        child: Box::new(body),
                    }
                }),
            });
        }
        if self.counts.dense_global > 0 {
            let attn = self.dense_global_attn.as_ref().unwrap().compile(b);
            let mlp = self.dense_mlp.as_ref().unwrap().compile(b);
            let body = CostNode::Sum(vec![attn, mlp]);
            ch.push(CostNode::Labeled {
                label: format!(
                    "dense_global [x{} Global NoPE + Dense ReLU2 MLP]",
                    self.counts.dense_global
                ),
                child: Box::new(if self.counts.dense_global == 1 {
                    body
                } else {
                    CostNode::Scale {
                        n: self.counts.dense_global,
                        child: Box::new(body),
                    }
                }),
            });
        }
        if self.counts.swa_moe > 0 {
            let attn = self.swa_moe_attn.as_ref().unwrap().compile(b);
            let ffn = self.swa_moe_ffn.as_ref().unwrap().compile(b);
            ch.push(CostNode::Labeled {
                label: format!(
                    "swa_moe_layers [x{} SWA-512 + MegaMoE EP1]",
                    self.counts.swa_moe
                ),
                child: Box::new(CostNode::Scale {
                    n: self.counts.swa_moe,
                    child: Box::new(CostNode::Sum(vec![attn, ffn])),
                }),
            });
        }
        if self.counts.global_moe > 0 {
            let attn = self.global_moe_attn.as_ref().unwrap().compile(b);
            let ffn = self.global_moe_ffn.as_ref().unwrap().compile(b);
            ch.push(CostNode::Labeled {
                label: format!(
                    "global_moe_layers [x{} Global NoPE + MegaMoE EP1]",
                    self.counts.global_moe
                ),
                child: Box::new(CostNode::Scale {
                    n: self.counts.global_moe,
                    child: Box::new(CostNode::Sum(vec![attn, ffn])),
                }),
            });
        }
        if let (Some(lm), Some(samp)) = (&self.lm_head, &self.sample) {
            ch.push(CostNode::Labeled {
                label: "epilogue".to_string(),
                child: Box::new(CostNode::Sum(vec![lm.compile(b), samp.compile(b)])),
            });
        }
        CostNode::Labeled {
            label: format!(
                "{}.stage_{} [layers {}..{}; TP1/EP1]",
                self.name, self.stage_index, self.layers.0, self.layers.1
            ),
            child: Box::new(CostNode::Sum(ch)),
        }
    }

    pub fn cost_tree(&self) -> CostTree {
        let mut b = CostTreeBuilder::new();
        let root = self.compile(&mut b);
        b.finish(root)
    }

    fn eval_step(&self, step: &PpStep, ev: &mut Evaluator) {
        let zero = step.num_tokens == 0;
        if let (Some(emb), Some(norm)) = (&self.embed_lookup, &self.l0_in_norm) {
            push(
                emb,
                ElementwiseKernelInput {
                    num_tokens: step.num_tokens,
                },
                zero,
                ev,
            );
            push(norm, RmsNormKernelInput { m: step.num_tokens }, zero, ev);
        }
        let attn_in = ErgoAttnTpWorkletInput {
            num_tokens: step.num_tokens,
            padded_tokens: step.num_tokens,
            shard_tokens: step.num_tokens,
            decode_kv_lens: step.decode_kv_lens.clone(),
            prefill_chunks: step.prefill_chunks.clone(),
        };
        let dense_in = ErgoDenseMlpTpWorkletInput {
            num_tokens: step.num_tokens,
            padded_tokens: step.num_tokens,
            shard_tokens: step.num_tokens,
        };
        let moe_in = ErgoMegaMoeEpWorkletInput {
            shard_tokens: step.num_tokens,
        };
        if let Some(attn) = &self.dense_swa_attn {
            attn.eval(&attn_in, ev);
            self.dense_mlp.as_ref().unwrap().eval(&dense_in, ev);
        }
        if let Some(attn) = &self.dense_global_attn {
            attn.eval(&attn_in, ev);
            self.dense_mlp.as_ref().unwrap().eval(&dense_in, ev);
        }
        if let (Some(attn), Some(ffn)) = (&self.swa_moe_attn, &self.swa_moe_ffn) {
            attn.eval(&attn_in, ev);
            ffn.eval(&moe_in, ev);
        }
        if let (Some(attn), Some(ffn)) = (&self.global_moe_attn, &self.global_moe_ffn) {
            attn.eval(&attn_in, ev);
            ffn.eval(&moe_in, ev);
        }
        if let (Some(lm), Some(samp)) = (&self.lm_head, &self.sample) {
            let l = step.logits_rows;
            let zero_l = l == 0;
            push(lm, SingleGemmKernelInput { m: l }, zero_l, ev);
            push(samp, ElementwiseKernelInput { num_tokens: l }, zero_l, ev);
        }
    }
}

impl IterwiseUnifiedModel for ErgoVllmMxfp4PpStageModel {
    fn check_input(&self, batch: &UnifiedArchInput) -> std::result::Result<(), String> {
        normalize_pp(batch, self.max_model_len, &self.cudagraph_capture_sizes).map(|_| ())
    }

    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        let step = normalize_pp(batch, self.max_model_len, &self.cudagraph_capture_sizes)
            .unwrap_or_else(|r| panic!("invalid ErgoVllmMxfp4PpStageModel input: {r}"));
        eval_compiled(&self.cost_flat, self.n_slots, slots, scratch, None, |ev| {
            self.eval_step(&step, ev);
        })
    }

    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        let step = normalize_pp(batch, self.max_model_len, &self.cudagraph_capture_sizes)
            .unwrap_or_else(|r| panic!("invalid ErgoVllmMxfp4PpStageModel input: {r}"));
        eval_compiled(
            &self.cost_flat,
            self.n_slots,
            slots,
            scratch,
            Some(inputs),
            |ev| {
                self.eval_step(&step, ev);
            },
        )
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.cost_tree().manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn gpus_per_replica(&self) -> u16 {
        1
    }

    fn num_attn_dp_groups(&self) -> u16 {
        1
    }

    fn num_attn_shards(&self) -> u16 {
        1
    }
}

/// Whole Ergo MXFP4 pipeline (`pp_size` stages, one `TP=1/EP=1` GPU per stage).
pub struct ErgoVllmMxfp4PpModel {
    name: String,
    hidden_size: u32,
    max_model_len: u32,
    cudagraph_capture_sizes: Vec<u32>,
    stages: Vec<Arc<ErgoVllmMxfp4PpStageModel>>,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
}

impl ErgoVllmMxfp4PpModel {
    pub fn pp_size(&self) -> u16 {
        self.stages.len() as u16
    }

    pub fn stages(&self) -> &[Arc<ErgoVllmMxfp4PpStageModel>] {
        &self.stages
    }

    /// The most constrained stage's Pool 0 KV layout (used by the head worker
    /// to size pipeline KV capacity).
    pub fn pipeline_kv_cache_layout(&self) -> KvCacheLayout {
        self.stage_kv_cache_layouts()
            .max_by_key(|layout| layout.per_token_bytes())
            .expect("a pipeline has stages")
            .clone()
    }

    pub fn stage_kv_cache_layouts(&self) -> impl Iterator<Item = &KvCacheLayout> {
        self.stages.iter().map(|s| &s.kv_cache_layout)
    }

    pub fn pipeline_kv_shares(&self) -> PipelineKvShares {
        PipelineKvShares::without_copies(
            self.stages
                .iter()
                .map(|s| s.kv_cache_layout.clone())
                .collect(),
        )
    }

    /// Bytes one token sends from stage `s` to `s + 1`: vLLM's PP
    /// `IntermediateTensors` carry `hidden_states` and `residual` in BF16.
    pub fn activation_bytes_per_token(&self) -> u64 {
        2 * u64::from(self.hidden_size) * u64::from(DType::Bf16.size_bytes())
    }

    pub fn cost_tree(&self) -> CostTree {
        let mut b = CostTreeBuilder::new();
        let stages = self.stages.iter().map(|s| s.compile(&mut b)).collect();
        b.finish(CostNode::Labeled {
            label: format!(
                "{} (ErgoVllmMxfp4PpModel) [PP{}; one TP1/EP1 GPU per stage; stages in sequence, no transfer; timing_context<={}]",
                self.name,
                self.stages.len(),
                self.max_model_len
            ),
            child: Box::new(CostNode::Sum(stages)),
        })
    }
}

impl IterwiseUnifiedModel for ErgoVllmMxfp4PpModel {
    fn check_input(&self, batch: &UnifiedArchInput) -> std::result::Result<(), String> {
        normalize_pp(batch, self.max_model_len, &self.cudagraph_capture_sizes).map(|_| ())
    }

    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        let step = normalize_pp(batch, self.max_model_len, &self.cudagraph_capture_sizes)
            .unwrap_or_else(|r| panic!("invalid ErgoVllmMxfp4PpModel input: {r}"));
        eval_compiled(&self.cost_flat, self.n_slots, slots, scratch, None, |ev| {
            for stage in &self.stages {
                stage.eval_step(&step, ev);
            }
        })
    }

    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        let step = normalize_pp(batch, self.max_model_len, &self.cudagraph_capture_sizes)
            .unwrap_or_else(|r| panic!("invalid ErgoVllmMxfp4PpModel input: {r}"));
        eval_compiled(
            &self.cost_flat,
            self.n_slots,
            slots,
            scratch,
            Some(inputs),
            |ev| {
                for stage in &self.stages {
                    stage.eval_step(&step, ev);
                }
            },
        )
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.cost_tree().manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.pipeline_kv_cache_layout()
    }

    fn gpus_per_replica(&self) -> u16 {
        self.pp_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        1
    }

    fn num_attn_shards(&self) -> u16 {
        1
    }
}

pub fn build(
    name: String,
    model: &ErgoModelCfg,
    parallel: ErgoPpParallel,
    demand: &ExpertDemand,
    bridge: &PerfApiBridge,
) -> std::result::Result<ErgoVllmMxfp4PpModel, BuildError> {
    let pp = parallel.pp_size;
    if pp == 0 || u32::from(pp) > model.num_hidden_layers {
        return Err(fit_failed(format!(
            "pp_size {pp} must be in 1..={}",
            model.num_hidden_layers
        )));
    }
    let g = parallel.gpu_name.as_str();
    let b = &parallel.backends;
    let h = model.hidden_size;
    let max_tokens = parallel.max_batch_tokens.max(
        parallel
            .cudagraph_capture_sizes
            .iter()
            .copied()
            .max()
            .unwrap_or(0),
    );

    let attn_cfg = |sliding_window: Option<u32>| ErgoAttnTpWorkletConfig {
        gpu_name: g.to_string(),
        tp_size: 1,
        hidden_size: h,
        num_qo_heads: model.num_attention_heads,
        num_kv_heads: model.num_key_value_heads,
        head_dim: model.head_dim,
        sliding_window,
        decode_q_len: 1,
        kv_block_size: KV_BLOCK_TOKENS,
        max_total_tokens: max_tokens,
        fused_ag_min_rows: DEFAULT_FUSED_AG_MIN_ROWS,
        fused_rs_min_rows: DEFAULT_FUSED_RS_MIN_ROWS,
        gemm_backends: b.bf16_gemm.clone(),
        elementwise_backends: b.elementwise.clone(),
        sp_collective_backends: b.sp_collective.clone(),
        fused_ag_backends: b.fused_ag_gemm.clone(),
        fused_rs_backends: b.cute_gemm_rs.clone(),
        attn_backends: b.trtllm_attn.clone(),
        kv_append_backends: b.kv_append.clone(),
        sandwich_norm_backends: b.sandwich_norm.clone(),
    };
    let dense_mlp_cfg = ErgoDenseMlpTpWorkletConfig {
        gpu_name: g.to_string(),
        tp_size: 1,
        hidden_size: h,
        intermediate_size: model.first_dense_intermediate_size,
        max_total_tokens: max_tokens,
        gemm_backends: b.bf16_gemm.clone(),
        elementwise_backends: b.elementwise.clone(),
        sp_collective_backends: b.sp_collective.clone(),
        sandwich_norm_backends: b.sandwich_norm.clone(),
    };
    let moe_cfg = ErgoMegaMoeEpWorkletConfig {
        gpu_name: g.to_string(),
        ep_size: 1,
        hidden_size: h,
        moe_intermediate_size: model.moe_intermediate_size,
        shared_intermediate_size: model.shared_intermediate_size,
        num_experts: model.num_experts,
        top_k: model.num_experts_per_tok,
        max_tokens_per_rank: max_tokens,
        expert_demand: demand.clone(),
        placement: SlotPlacement::Contiguous,
        router_backends: b.router_gemm.clone(),
        topk_backends: b.topk.clone(),
        mega_moe_backends: b.mega_moe.clone(),
        sandwich_norm_backends: b.sandwich_norm.clone(),
    };

    let ranges = pp_indices(model.num_hidden_layers, pp);
    let last_idx = ranges.len() - 1;
    let mut stages = Vec::with_capacity(ranges.len());

    for (stage_index, layers) in ranges.into_iter().enumerate() {
        let counts = ErgoStageLayerCounts::of(layers, model);
        let prefix = format!("{name}.stage_{stage_index}");

        let (embed_lookup, l0_in_norm) = if stage_index == 0 {
            let pro = format!("{prefix}.prologue");
            let emb = atomic(
                &pro,
                "embed_lookup",
                ElementwiseKernelConfig {
                    backends: b.elementwise.clone(),
                    gpu_name: g.to_string(),
                    input_bytes_per_token: (8 + 4 * h).into(),
                    output_bytes_per_token: (4 * h).into(),
                },
                ElementwiseKernel::build,
                bridge,
            )?;
            let norm = atomic(
                &pro,
                "l0_in_norm",
                RmsNormKernelConfig {
                    backends: b.rms_norm.clone(),
                    gpu_name: g.to_string(),
                    hidden: h.into(),
                    dtype: DType::Bf16,
                },
                RmsNormKernel::build,
                bridge,
            )?;
            (Some(emb), Some(norm))
        } else {
            (None, None)
        };

        let dense_swa_attn = if counts.dense_swa > 0 {
            Some(ErgoAttnTpWorklet::build(
                format!("{prefix}.dense_swa.attn"),
                ErgoAttnTpWorklet::resolve_config(&attn_cfg(Some(model.local_attention_window))),
                bridge,
            )?)
        } else {
            None
        };
        let dense_global_attn = if counts.dense_global > 0 {
            Some(ErgoAttnTpWorklet::build(
                format!("{prefix}.dense_global.attn"),
                ErgoAttnTpWorklet::resolve_config(&attn_cfg(None)),
                bridge,
            )?)
        } else {
            None
        };
        let dense_mlp = if counts.dense_swa > 0 || counts.dense_global > 0 {
            Some(ErgoDenseMlpTpWorklet::build(
                format!("{prefix}.dense_mlp"),
                ErgoDenseMlpTpWorklet::resolve_config(&dense_mlp_cfg),
                bridge,
            )?)
        } else {
            None
        };

        let (swa_moe_attn, swa_moe_ffn) = if counts.swa_moe > 0 {
            (
                Some(ErgoAttnTpWorklet::build(
                    format!("{prefix}.swa_moe_layers.attn"),
                    ErgoAttnTpWorklet::resolve_config(&attn_cfg(Some(
                        model.local_attention_window,
                    ))),
                    bridge,
                )?),
                Some(ErgoMegaMoeEpWorklet::build(
                    format!("{prefix}.swa_moe_layers.mega_moe"),
                    ErgoMegaMoeEpWorklet::resolve_config(&moe_cfg),
                    bridge,
                )?),
            )
        } else {
            (None, None)
        };

        let (global_moe_attn, global_moe_ffn) = if counts.global_moe > 0 {
            (
                Some(ErgoAttnTpWorklet::build(
                    format!("{prefix}.global_moe_layers.attn"),
                    ErgoAttnTpWorklet::resolve_config(&attn_cfg(None)),
                    bridge,
                )?),
                Some(ErgoMegaMoeEpWorklet::build(
                    format!("{prefix}.global_moe_layers.mega_moe"),
                    ErgoMegaMoeEpWorklet::resolve_config(&moe_cfg),
                    bridge,
                )?),
            )
        } else {
            (None, None)
        };

        let (lm_head, sample) = if stage_index == last_idx {
            let epi = format!("{prefix}.epilogue");
            let lm = atomic(
                &epi,
                "lm_head",
                SingleGemmKernelConfig {
                    backends: b.bf16_gemm.clone(),
                    gpu_name: g.to_string(),
                    n: model.vocab_size.into(),
                    k: h.into(),
                    dtype: DType::Bf16,
                },
                SingleGemmKernel::build,
                bridge,
            )?;
            let samp = atomic(
                &epi,
                "sample",
                ElementwiseKernelConfig {
                    backends: vec!["torch_vllm"],
                    gpu_name: g.to_string(),
                    input_bytes_per_token: (2 * model.vocab_size).into(),
                    output_bytes_per_token: 8.into(),
                },
                ElementwiseKernel::build,
                bridge,
            )?;
            (Some(lm), Some(samp))
        } else {
            (None, None)
        };

        let kv_cache_layout = stage_kv_cache_layout(model, counts);
        let mut stage = ErgoVllmMxfp4PpStageModel {
            name: name.clone(),
            stage_index,
            layers,
            counts,
            max_model_len: parallel.max_model_len,
            cudagraph_capture_sizes: parallel.cudagraph_capture_sizes.clone(),
            embed_lookup,
            l0_in_norm,
            dense_swa_attn,
            dense_global_attn,
            dense_mlp,
            swa_moe_attn,
            swa_moe_ffn,
            global_moe_attn,
            global_moe_ffn,
            lm_head,
            sample,
            cost_flat: Vec::new(),
            n_slots: 0,
            kv_cache_layout,
        };
        let tree = stage.cost_tree();
        stage.n_slots = tree.n_slots();
        stage.cost_flat = tree.flatten();
        stages.push(Arc::new(stage));
    }

    let mut out = ErgoVllmMxfp4PpModel {
        name,
        hidden_size: h,
        max_model_len: parallel.max_model_len,
        cudagraph_capture_sizes: parallel.cudagraph_capture_sizes,
        stages,
        cost_flat: Vec::new(),
        n_slots: 0,
    };
    let tree = out.cost_tree();
    out.n_slots = tree.n_slots();
    out.cost_flat = tree.flatten();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::contract::ArchGroupInput;
    use crate::timing::routing::RoutingDistribution;
    use std::path::Path;

    fn load_target() -> ErgoModelCfg {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        ErgoModelCfg::from_json(&root.join("model/config/ergo_mxfp4.json")).unwrap()
    }

    #[test]
    fn pp8_layer_split_weights_and_kv_layout() {
        let m = load_target();
        let ranges = pp_indices(m.num_hidden_layers, 8);
        assert_eq!(ranges.len(), 8);
        let gib = (1u64 << 30) as f64;

        let mut total_dense = 0;
        let mut total_swa_moe = 0;
        let mut total_global_moe = 0;

        for (idx, range) in ranges.iter().copied().enumerate() {
            assert_eq!(range.1 - range.0, 8);
            let c = ErgoStageLayerCounts::of(range, &m);
            assert_eq!(c.global_layers(), 2);
            assert_eq!(c.swa_layers(), 6);
            total_dense += c.dense_swa + c.dense_global;
            total_swa_moe += c.swa_moe;
            total_global_moe += c.global_moe;

            // Every PP8 stage has identical Pool 0 KV footprint:
            // 2 global FP8 layers = 4,096 B/tok; 6 SWA-512 BF16 layers = 24,576 B/tok.
            let kv = stage_kv_cache_layout(&m, c);
            assert_eq!(kv.parts.len(), 2);
            assert_eq!(kv.parts[0].per_gpu_bytes_per_entry(), 4096.0);
            assert_eq!(kv.parts[1].per_gpu_bytes_per_entry(), 24_576.0);
            assert_eq!(kv.engine.block_tokens, Some(32));
            assert_eq!(kv.engine.fixed_device_bytes, 262_144);

            let w_gib = stage_weight_bytes(&m, c, idx == 0, idx == 7) as f64 / gib;
            assert!(
                w_gib > 70.0 && w_gib < 86.0,
                "stage {idx} weight {w_gib:.2} GiB should fit comfortably on 180 GiB B200"
            );
        }
        assert_eq!(total_dense, 1);
        assert_eq!(total_swa_moe, 47);
        assert_eq!(total_global_moe, 16);
    }

    #[test]
    fn pp8_builds_with_zero_tp_comm_and_evals_all_stages() {
        let m = load_target();
        let routing = RoutingDistribution::uniform(m.num_experts);
        let demand = ExpertDemand::popularity(&routing, m.num_moe_layers());
        let bridge = PerfApiBridge::structure_only();
        let parallel = ErgoPpParallel {
            pp_size: 8,
            gpu_name: "NVIDIA B200".to_string(),
            max_model_len: 131_072,
            max_batch_tokens: 8192,
            cudagraph_capture_sizes: vec![],
            backends: ErgoBackends::default(),
        };
        let pipeline = build("ergo_pp8".to_string(), &m, parallel, &demand, &bridge).unwrap();
        assert_eq!(pipeline.pp_size(), 8);
        assert_eq!(pipeline.gpus_per_replica(), 8);
        assert_eq!(pipeline.activation_bytes_per_token(), 2 * 8192 * 2);

        let manifest = pipeline.cost_log_manifest();
        let names: Vec<&str> = manifest.slots.iter().map(|s| s.name.as_str()).collect();
        for forbidden in [
            "embed_rs",
            "wqkv_ag",
            "wqkv_fused_ag",
            "wo_rs",
            "wo_fused_rs",
            "up_ag",
            "down_rs",
            "final_ag",
            "batch_sharded_all_to_all",
        ] {
            assert!(
                !names.iter().any(|n| n.contains(forbidden)),
                "PP8 (TP=1) must not contain TP comm leaf {forbidden}"
            );
        }

        let batch = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![ArchGroupInput {
                batch_tokens: 514,
                prefill_tokens: 512,
                decode_tokens: 2,
                prefill_chunk_pairs: vec![(0, 512)],
                decode_kv_lens: vec![4096, 8192],
                total_kv_len: 4096 + 8192,
            }],
            tokens_per_source_rank: vec![514],
            back_pass: None,
        };
        let mut slots = Vec::new();
        let mut scratch = Vec::new();
        let mut inputs = Vec::new();
        pipeline.eval_iter_with_inputs(&batch, &mut slots, &mut scratch, &mut inputs);
        assert_eq!(slots.len(), manifest.slots.len());

        for stage in pipeline.stages() {
            stage.eval_iter_with_inputs(&batch, &mut slots, &mut scratch, &mut inputs);
            assert_eq!(slots.len(), stage.cost_log_manifest().slots.len());
        }

        // Verify short extend (prefix=100_000, append=1) routes into attn_decode
        // while (prefix=0, append=1) stays in attn_prefill.
        let stage0 = &pipeline.stages()[0];
        let s0_manifest = stage0.cost_log_manifest();
        let i_dec = s0_manifest
            .slots
            .iter()
            .position(|s| s.name.ends_with("global_moe_layers.attn.attn_decode"))
            .unwrap();
        let i_pre = s0_manifest
            .slots
            .iter()
            .position(|s| s.name.ends_with("global_moe_layers.attn.attn_prefill"))
            .unwrap();

        let hit = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![ArchGroupInput {
                batch_tokens: 1,
                prefill_tokens: 1,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(100_000, 1)],
                decode_kv_lens: vec![],
                total_kv_len: 100_001,
            }],
            tokens_per_source_rank: vec![1],
            back_pass: None,
        };
        stage0.eval_iter_with_inputs(&hit, &mut slots, &mut scratch, &mut inputs);
        match &inputs[i_dec] {
            SlotInput::PagedAttnBatchDecode(inp) => {
                assert_eq!(inp.batch_size, 1);
                assert_eq!(inp.max_kv_len, 100_001);
            }
            _ => panic!("PP8: expected decode for (100_000, 1)"),
        }
        match &inputs[i_pre] {
            SlotInput::PagedAttnBatchPrefill(inp) => assert!(inp.requests.is_empty()),
            _ => panic!("PP8: expected empty prefill for (100_000, 1)"),
        }
        assert_eq!(slots[i_pre].m.time_ms, 0.0);

        let prompt1 = UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            groups: vec![ArchGroupInput {
                batch_tokens: 1,
                prefill_tokens: 1,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(0, 1)],
                decode_kv_lens: vec![],
                total_kv_len: 1,
            }],
            tokens_per_source_rank: vec![1],
            back_pass: None,
        };
        stage0.eval_iter_with_inputs(&prompt1, &mut slots, &mut scratch, &mut inputs);
        match &inputs[i_pre] {
            SlotInput::PagedAttnBatchPrefill(inp) => assert_eq!(inp.requests, vec![(0, 1)]),
            _ => panic!("PP8: expected prefill [(0, 1)]"),
        }
        match &inputs[i_dec] {
            SlotInput::PagedAttnBatchDecode(inp) => assert_eq!(inp.batch_size, 0),
            _ => panic!("PP8: expected 0 decode for (0, 1)"),
        }
    }
}
