//! MiniMax-M4 (speculative: no checkpoint, no framework implementation; the
//! tech report is the only source, see `model/config/minimax_m4.README.md`)
//! on one 8-GPU NVLink node verifying its DSpark block proposer, as a
//! well-configured engine would run it (best available kernels, user rule):
//!
//! - `minimax_m4_tp_attn_ep_moe_dspark`: TP8 attention + dense FFN with a
//!   sequence-parallel residual (all-gather before, reduce-scatter after
//!   each TP section), MegaMoE EP8 on each rank's residual shard;
//! - `minimax_m4_dp_attn_ep_moe_dspark`: DP8 attention + dense FFN (each
//!   rank its own requests, all 128 heads), MegaMoE EP8 on each rank's batch.
//!
//! - `minimax_m4_owner_attn_ep_moe_dspark`: request-owned attention with
//!   TP-sharded projections (M4 tech report §3.3.1): every rank owns its
//!   requests (KV, index cache, indexer, 128-head attention on that rank only)
//!   while W_q / W_o are sharded over a projection group of `tp_size` ranks
//!   (`MinimaxM4AttnOwnerTpWorklet`); everything else is the TP arch at
//!   `tp_size` over `dp_size = 8 / tp_size` groups.
//!
//! All are this one model at `tp_size x dp_size = 8` (the selectors fix the
//! split); the DP arch is the TP graph at `tp_size = 1` fanned out over 8
//! attention DP groups, exactly as Ergo's TP x DP arch does. In the owner
//! arch the scheduler sees `tp_size x dp_size` attention owners (one per
//! rank, one KV pool each); a projection group gathers its owners' rows.
//!
//! ```text
//! prologue        embed_lookup (BF16, vocab-parallel), [tp>1] embed_rs
//! layer_0         MSA2 attention (+ the step's paged-logits schedule) + dense FFN
//! dense_layers    MSA2 attention + SwiGLU FP8 dense FFN            (x3)
//! moe_layers      MSA2 attention + routed/shared MoE over EP        (x64):
//!                 `mega_moe` (default) gate + DeepGEMM fused EP MoE and shared expert
//!                 `ag_rs` gate + MXFP8 all-gather + TRT-LLM MXFP4 MoE
//!                 + reduce-scatter + FP8 shared expert
//! aux_gather      [tp>1] row_all_gather of the 5 DSpark target layers
//! epilogue        final_norm, [tp>1] final_ag, lm_head, batch-sharded sampling
//! draft           DSpark: fc, 5 SWA-32768 BF16 layers, lm_head, 8 Markov steps
//!                 (Ergo's draft stage, `ergo_vllm_mxfp4_tp_attn_ep_moe_dspark`)
//! ```

use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde_json::Value;

use crate::arch::contract::{split_short_appends, SpeculativeArchInput, SpeculativeUnifiedModel};
use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::{
    graph_padded, DraftStage, DraftStep, ErgoBackends, ErgoDsparkCfg, ErgoParallel,
};
use crate::arch::kv_layout::{
    ElementType, EngineOverhead, KvCacheLayout, KvCachePart, KvPrecision, ModelRole, PartStorage,
};
pub mod pp;
mod target;
pub use target::MinimaxM4TargetModel;
use crate::worklet::minimax_m4_attn_cp_tp::{collective, MinimaxM4AttnCpTpWorklet, CP_RANKS};
use crate::timing::kernels::{FixedCollectiveKernel, FixedCollectiveKernelInput, FixedCollectiveOp};
use crate::common::Fabric;
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, MoeEpReduceScatterKernel,
    MoeEpReduceScatterKernelConfig, ResidualRmsNormKernel, ResidualRmsNormKernelConfig,
    ResidualRmsNormKernelInput, RowAllGatherKernel, RowAllGatherKernelConfig, SingleGemmKernel,
    SingleGemmKernelConfig, SingleGemmKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, SlotInput,
};
use crate::worklet::minimax_m4_ag_moe_ep::{
    MinimaxM4AgMoeEpWorklet, MinimaxM4AgMoeEpWorkletConfig, MinimaxM4AgMoeEpWorkletInput,
};
use crate::worklet::minimax_m4_attn_owner_tp::{
    MinimaxM4AttnOwnerTpWorklet, MinimaxM4AttnOwnerTpWorkletInput, OwnerAttnInput,
};
use crate::worklet::minimax_m4_attn_tp::{
    index_key_bytes, IndexerSplit, MinimaxM4AttnTpWorklet, MinimaxM4AttnTpWorkletConfig,
    MinimaxM4AttnTpWorkletInput,
};
use crate::worklet::minimax_m4_dense_mlp_tp::{
    MinimaxM4DenseMlpTpWorklet, MinimaxM4DenseMlpTpWorkletConfig, MinimaxM4DenseMlpTpWorkletInput,
};
use crate::worklet::minimax_m4_mega_moe_ep::{
    MinimaxM4MegaMoeEpWorklet, MinimaxM4MegaMoeEpWorkletConfig, MinimaxM4MegaMoeEpWorkletInput,
};

const ARCH_KIND: &str = "minimax_m4_ep_moe_dspark";

/// KV page in tokens: one MSA2 selection block (report §3.1, "KV block size").
pub const KV_BLOCK_TOKENS: u32 = 16;

/// Compressed index keys per index-cache page (256 tokens): a page size the
/// DeepGEMM SM100 paged logits kernel takes (32/64/128 keys).
pub const INDEX_PAGE_KEYS: u32 = 64;

fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

fn u_field(obj: &Value, key: &str) -> Result<u32> {
    let v = obj
        .get(key)
        .and_then(Value::as_u64)
        .with_context(|| format!("missing integer field `{key}`"))?;
    u32::try_from(v).with_context(|| format!("field `{key}` = {v} overflows u32"))
}

// ---------------------------------------------------------------------------
// Model config

#[derive(Clone, Debug)]
pub struct MinimaxM4ModelCfg {
    pub hidden_size: u32,
    pub num_hidden_layers: u32,
    pub first_k_dense_replace: u32,
    pub intermediate_size: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub qk_rope_head_dim: u32,
    pub v_head_dim: u32,
    pub sparse_block_size: u32,
    pub sparse_topk_blocks: u32,
    pub index_n_heads: u32,
    pub index_head_dim: u32,
    pub index_rope_head_dim: u32,
    pub index_compress_ratio: u32,
    pub n_routed_experts: u32,
    pub num_experts_per_tok: u32,
    pub n_shared_experts: u32,
    pub moe_intermediate_size: u32,
    pub scoring_func: String,
    pub vocab_size: u32,
}

impl MinimaxM4ModelCfg {
    pub fn from_json(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("reading MiniMax-M4 config {}", path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .with_context(|| format!("parsing MiniMax-M4 config {}", path.display()))?;
        let cfg = Self {
            hidden_size: u_field(&root, "hidden_size")?,
            num_hidden_layers: u_field(&root, "num_hidden_layers")?,
            first_k_dense_replace: u_field(&root, "first_k_dense_replace")?,
            intermediate_size: u_field(&root, "intermediate_size")?,
            num_attention_heads: u_field(&root, "num_attention_heads")?,
            num_key_value_heads: u_field(&root, "num_key_value_heads")?,
            head_dim: u_field(&root, "head_dim")?,
            qk_rope_head_dim: u_field(&root, "qk_rope_head_dim")?,
            v_head_dim: u_field(&root, "v_head_dim")?,
            sparse_block_size: u_field(&root, "sparse_block_size")?,
            sparse_topk_blocks: u_field(&root, "sparse_topk_blocks")?,
            index_n_heads: u_field(&root, "index_n_heads")?,
            index_head_dim: u_field(&root, "index_head_dim")?,
            index_rope_head_dim: u_field(&root, "index_rope_head_dim")?,
            index_compress_ratio: u_field(&root, "index_compress_ratio")?,
            n_routed_experts: u_field(&root, "n_routed_experts")?,
            num_experts_per_tok: u_field(&root, "num_experts_per_tok")?,
            n_shared_experts: u_field(&root, "n_shared_experts")?,
            moe_intermediate_size: u_field(&root, "moe_intermediate_size")?,
            scoring_func: root
                .get("scoring_func")
                .and_then(Value::as_str)
                .context("missing string field `scoring_func`")?
                .to_string(),
            vocab_size: u_field(&root, "vocab_size")?,
        };
        ensure!(
            cfg.num_key_value_heads == 1,
            "MSA2 caches one shared KV vector per token (num_key_value_heads 1), got {}",
            cfg.num_key_value_heads
        );
        ensure!(
            cfg.v_head_dim + cfg.qk_rope_head_dim == cfg.head_dim,
            "V is the nope slice of the cached vector: v_head_dim {} + rope {} != head_dim {}",
            cfg.v_head_dim,
            cfg.qk_rope_head_dim,
            cfg.head_dim
        );
        ensure!(
            cfg.first_k_dense_replace < cfg.num_hidden_layers,
            "first_k_dense_replace {} must leave MoE layers",
            cfg.first_k_dense_replace
        );
        Ok(cfg)
    }

    pub fn num_dense_layers(&self) -> u32 {
        self.first_k_dense_replace
    }

    pub fn num_moe_layers(&self) -> u32 {
        self.num_hidden_layers - self.first_k_dense_replace
    }

    fn attn_params_per_layer(&self) -> u64 {
        let h = u64::from(self.hidden_size);
        let q = u64::from(self.num_attention_heads) * u64::from(self.head_dim);
        let kv = u64::from(self.head_dim);
        let o = u64::from(self.num_attention_heads) * u64::from(self.v_head_dim);
        let index = (u64::from(self.index_n_heads) + 1) * u64::from(self.index_head_dim);
        (q + kv + o + index) * h
    }

    fn expert_params(&self) -> u64 {
        3 * u64::from(self.moe_intermediate_size) * u64::from(self.hidden_size)
    }

    /// Total parameters (embedding and LM head included).
    pub fn total_params(&self) -> u64 {
        let h = u64::from(self.hidden_size);
        let layers = u64::from(self.num_hidden_layers);
        let dense = u64::from(self.num_dense_layers()) * 3 * u64::from(self.intermediate_size) * h;
        let moe = u64::from(self.num_moe_layers())
            * (u64::from(self.n_routed_experts + self.n_shared_experts) * self.expert_params()
                + u64::from(self.n_routed_experts) * h);
        let embed_head = 2 * u64::from(self.vocab_size) * h;
        layers * self.attn_params_per_layer() + dense + moe + embed_head
    }

    /// Parameters a token activates, embedding and LM head excluded.
    pub fn active_params(&self) -> u64 {
        let h = u64::from(self.hidden_size);
        let layers = u64::from(self.num_hidden_layers);
        let dense = u64::from(self.num_dense_layers()) * 3 * u64::from(self.intermediate_size) * h;
        let moe = u64::from(self.num_moe_layers())
            * (u64::from(self.num_experts_per_tok + self.n_shared_experts) * self.expert_params()
                + u64::from(self.n_routed_experts) * h);
        layers * self.attn_params_per_layer() + dense + moe
    }

    /// Resident target weight bytes per GPU under attention/dense TP `tp` and
    /// expert EP `ep`: BF16 embedding and LM head (vocab-parallel over TP),
    /// FP8 attention, indexer, dense FFN and shared expert, MXFP4 routed
    /// experts (17/32 B per element: E2M1 + a UE8M0 scale per 32), BF16 router.
    pub fn per_gpu_weight_bytes(&self, tp: u32, ep: u32) -> u64 {
        let h = u64::from(self.hidden_size);
        let tp64 = u64::from(tp);
        let embed_head = 2 * (u64::from(self.vocab_size) / tp64) * h * 2;
        let heads = u64::from(self.num_attention_heads) / tp64;
        let attn = u64::from(self.num_hidden_layers)
            * (heads * u64::from(self.head_dim)
                + u64::from(self.head_dim)
                + heads * u64::from(self.v_head_dim)
                + (u64::from(self.index_n_heads) + 1) * u64::from(self.index_head_dim))
            * h;
        let dense = u64::from(self.num_dense_layers())
            * 3
            * (u64::from(self.intermediate_size) / tp64)
            * h;
        let local_experts = u64::from(self.n_routed_experts / ep);
        let moe = u64::from(self.num_moe_layers())
            * (local_experts * self.expert_params() * 17 / 32
                + u64::from(self.n_shared_experts) * self.expert_params()
                + u64::from(self.n_routed_experts) * h * 2);
        embed_head + attn + dense + moe
    }
}

// ---------------------------------------------------------------------------
// Backends & Parallelism

#[derive(Clone, Debug)]
pub struct MinimaxM4Backends {
    pub fp8_gemm: Vec<&'static str>,
    pub bf16_gemm: Vec<&'static str>,
    pub elementwise: Vec<&'static str>,
    pub norm: Vec<&'static str>,
    pub act: Vec<&'static str>,
    pub sp_collective: Vec<&'static str>,
    pub mega_gate: Vec<&'static str>,
    pub mega_moe: Vec<&'static str>,
    /// `ag_rs` path: EP all-gather / reduce-scatter and the fused experts.
    pub ep_dispatch: Vec<&'static str>,
    pub ep_combine: Vec<&'static str>,
    pub fused_moe: Vec<&'static str>,
    /// Candidate MSA2 decode and verification kernels, selected per shape.
    pub sparse_attn_decode: Vec<&'static str>,
    /// Candidate MSA2 prefill kernels, selected per shape.
    pub sparse_attn_prefill: Vec<&'static str>,
    /// MSA2 QK glue (`qk_norm_rope_fp8_kv_write`, shared-vector variant).
    pub qk_glue: Vec<&'static str>,
    /// `CompressedBlockIndexerOp` backends (see its config).
    pub indexer_kv: Vec<&'static str>,
    pub indexer_logits: Vec<&'static str>,
    pub indexer_decode_logits: Vec<&'static str>,
    pub indexer_block_max: Vec<&'static str>,
    pub indexer_topk: Vec<&'static str>,
    pub indexer_elementwise: Vec<&'static str>,
    pub fused_ag_gemm: Vec<&'static str>,
    pub cute_gemm_rs: Vec<&'static str>,
}

impl Default for MinimaxM4Backends {
    fn default() -> Self {
        Self {
            fp8_gemm: vec!["deepgemm"],
            bf16_gemm: vec!["torch_linear_vllm"],
            elementwise: vec!["triton_vllm"],
            norm: vec!["vllm_cuda"],
            act: vec!["vllm_cuda"],
            sp_collective: vec!["mnnvl_lamport"],
            mega_gate: vec!["deepgemm_sm100"],
            mega_moe: vec!["deepgemm_sm100"],
            // The MNNVL Lamport quantized gather takes NVFP4 only (B200 fill).
            ep_dispatch: vec!["vllm_pynccl"],
            ep_combine: vec!["mnnvl_lamport"],
            fused_moe: vec!["flashinfer_trtllm_sm100_mxfp4"],
            sparse_attn_decode: vec!["cute_paged_decode", "gluon_paged_tcgen05", "split_decode", "tilelang", "triton"],
            sparse_attn_prefill: vec!["fa4_paged_prefill", "sm100_paged_umma", "tilelang", "triton"],
            qk_glue: vec!["triton_shared_kv"],
            indexer_kv: vec!["tilelang"],
            indexer_logits: vec!["deepgemm_sm100"],
            indexer_decode_logits: vec!["deepgemm_fp4"],
            indexer_block_max: vec!["tilelang"],
            indexer_topk: vec!["deep_select"],
            indexer_elementwise: vec!["triton"],
            fused_ag_gemm: vec!["vllm_symm_mem"],
            cute_gemm_rs: vec!["vllm_cutedsl"],
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttentionLayout {
    /// A scheduler group shards its attention heads over one or more ranks.
    HeadParallel,
    /// Each request and its full-head attention remain on one rank.
    RequestOwned,
    /// Eight ranks split a prefill chunk's rows and replicate its KV.
    ContextParallel,
}

#[derive(Clone, Debug)]
pub struct MinimaxM4Parallel {
    pub tp_size: u16,
    pub dp_size: u16,
    pub gpu_name: String,
    pub max_model_len: u32,
    pub max_batch_tokens: u32,
    pub cudagraph_capture_sizes: Vec<u32>,
    pub draft_tokens: u32,
    /// Padded rows from which TP sections use the fused BF16 all-gather +
    /// GEMM / GEMM + reduce-scatter instead of the FP8 GEMM paths.
    pub fused_ag_min_rows: u32,
    pub fused_rs_min_rows: u32,
    pub moe_path: MoePath,
    pub attention_layout: AttentionLayout,
    pub draft_nccl_all_reduce: bool,
    /// Placement of the block indexer on the TP attention ranks (TP arch
    /// only; owner and CP attention run it on each rank's own rows).
    pub indexer_split: IndexerSplit,
    pub backends: MinimaxM4Backends,
}

/// How the routed experts reach the EP group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoePath {
    /// Gate, MXFP8 all-gather, TRT-LLM MXFP4 fused MoE, reduce-scatter, FP8
    /// shared expert (`MinimaxM4AgMoeEpWorklet`).
    AgRs,
    /// Gate + DeepGEMM MegaMoE with the shared expert fused
    /// (`MinimaxM4MegaMoeEpWorklet`).
    MegaMoe,
}

impl MoePath {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "ag_rs" => Ok(Self::AgRs),
            "mega_moe" => Ok(Self::MegaMoe),
            other => anyhow::bail!("moe_path must be ag_rs or mega_moe, got {other:?}"),
        }
    }
}

impl MinimaxM4Parallel {
    pub fn ep_size(&self) -> u16 {
        self.tp_size * self.dp_size
    }

    /// Attention DP groups the scheduler fills: one per rank under owner
    /// attention, else one per TP group.
    pub fn attn_owner_groups(&self) -> u16 {
        match self.attention_layout {
            AttentionLayout::ContextParallel => 1,
            AttentionLayout::RequestOwned => self.ep_size(),
            AttentionLayout::HeadParallel => self.dp_size,
        }
    }

    /// Ranks one request's attention state is placed on.
    pub fn attn_shards(&self) -> u16 {
        match self.attention_layout {
            AttentionLayout::ContextParallel => CP_RANKS as u16,
            AttentionLayout::RequestOwned => 1,
            AttentionLayout::HeadParallel => self.tp_size,
        }
    }

    pub fn max_step_rows(&self) -> u32 {
        self.cudagraph_capture_sizes
            .iter()
            .copied()
            .max()
            .unwrap_or(self.max_batch_tokens)
            .max(self.max_batch_tokens)
    }

    /// The Ergo parallel record the shared DSpark draft stage reads (TP,
    /// GPU, step rows, draft tokens and the Ergo draft kernels).
    fn draft_parallel(&self) -> ErgoParallel {
        let mut backends = ErgoBackends {
            bf16_gemm: self.backends.bf16_gemm.clone(),
            elementwise: self.backends.elementwise.clone(),
            rms_norm: self.backends.norm.clone(),
            act: self.backends.act.clone(),
            ..ErgoBackends::default()
        };
        if self.draft_nccl_all_reduce {
            backends.draft_ar_fusion.clear();
        }
        ErgoParallel {
            tp_size: self.tp_size,
            dp_size: self.dp_size,
            gpu_name: self.gpu_name.clone(),
            ep_fabric: Fabric::Nvlink,
            max_model_len: self.max_model_len,
            max_batch_tokens: self.max_batch_tokens,
            cudagraph_capture_sizes: self.cudagraph_capture_sizes.clone(),
            draft_tokens: self.draft_tokens,
            fused_ag_min_rows: u32::MAX,
            fused_rs_min_rows: u32::MAX,
            backends,
        }
    }
}

// ---------------------------------------------------------------------------
// KV cache layout

/// Every part the model holds, per one copy, placed on the `tp` attention
/// shards of a DP group (`tp` = 1 under owner attention: the owner holds it
/// all; the DSpark draft pool, which runs TP over the projection group, is
/// then counted whole on the owner, the group mean):
/// - `msa2_kv`: one 256-d FP8 E4M3 vector per token per layer (K = it, V =
///   its nope slice; no block scale), replicated on every TP rank (one KV head);
/// - `msa2_index`: one compressed index key per 4 tokens per layer, 128 FP4
///   values + UE8M0 scales per 32 (ASSUMED MX layout), replicated;
/// - not listed: the 4:1 key compressor's pending state (at most 3 index
///   keys per layer, ~100 KB per request), which a prefix hit recomputes from
///   the last <= 3 tokens; listing it as a window would make vLLM-style
///   accounting charge its in-flight tokens (~0.5 GiB per request);
/// - `dspark_draft`: 5 BF16 SWA-32768 GQA layers (8 KV heads x 128), its own
///   pool (a well-configured engine sizes the draft pool to its window).
pub fn kv_cache_layout(model: &MinimaxM4ModelCfg, draft: &ErgoDsparkCfg, tp_size: u16) -> KvCacheLayout {
    let tp = u32::from(tp_size);
    let layers = u64::from(model.num_hidden_layers);
    let kv_bpt = layers * u64::from(model.head_dim); // FP8: 1 B/elem
    let index_entry = layers * u64::from(index_key_bytes(model.index_head_dim));
    let draft_bpt = u64::from(draft.num_hidden_layers)
        * 2
        * u64::from(draft.num_key_value_heads)
        * u64::from(draft.head_dim)
        * 2;
    KvCacheLayout::new()
        .with_part(KvCachePart::per_token("msa2_kv", kv_bpt, KvPrecision::FP8_E4M3).replicated(tp))
        .with_part(
            KvCachePart::compressed(
                "msa2_index",
                model.index_compress_ratio,
                index_entry,
                KvPrecision::block_scaled(ElementType::Fp4E2m1, ElementType::Ue8m0, 32),
            )
            .replicated(tp),
        )
        .with_part(
            KvCachePart::sliding_window(
                "dspark_draft",
                draft.sliding_window,
                draft_bpt,
                KvPrecision::BF16,
            )
            .held_by(ModelRole::Draft)
            .stored_in(PartStorage::OwnPool)
            .sharded(tp),
        )
        .with_engine(EngineOverhead {
            block_tokens: Some(KV_BLOCK_TOKENS),
            fixed_device_bytes: 0,
        })
}

// ---------------------------------------------------------------------------
// Helpers

/// The scoring function the mega gate kernel runs for the model's own: the
/// kernel supports only `sqrtsoftplus`, which stands for `sigmoid` (proxy).
fn gate_scoring_proxy(model_scoring: &str) -> String {
    match model_scoring {
        "sigmoid" | "sqrtsoftplus" => "sqrtsoftplus".to_string(),
        other => other.to_string(),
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
    Ok(Op::new(name.clone(), std::sync::Arc::new(build(name, cfg, bridge)?)))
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

fn ew(b: &MinimaxM4Backends, gpu: &str, input: u32, output: u32) -> ElementwiseKernelConfig {
    ElementwiseKernelConfig {
        backends: b.elementwise.clone(),
        gpu_name: gpu.to_string(),
        input_bytes_per_token: input.into(),
        output_bytes_per_token: output.into(),
    }
}

fn row_all_gather(b: &MinimaxM4Backends, gpu: &str, tp: u32, h: u32, max_total: u32) -> RowAllGatherKernelConfig {
    RowAllGatherKernelConfig {
        backends: b.sp_collective.clone(),
        gpu_name: gpu.to_string(),
        num_gpus: tp,
        hidden_size: h.into(),
        dtype: DType::Bf16,
        fabric: Fabric::Nvlink.as_str().to_string(),
        max_total_tokens: max_total,
        extra_total_tokens: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// L4 model

pub struct MinimaxM4Model {
    name: String,
    parallel: MinimaxM4Parallel,
    num_dense_layers: u32,
    num_moe_layers: u32,
    num_aux_layers: u32,
    prefix_broadcast: Option<Op<FixedCollectiveKernel>>,
    index_compress_ratio: u32,
    embed_lookup: Op<ElementwiseKernel>,
    embed_rs: Option<Op<MoeEpReduceScatterKernel>>,
    layer0_attn: AttnSublayer,
    dense_attn: AttnSublayer,
    dense_mlp: MinimaxM4DenseMlpTpWorklet,
    moe_attn: AttnSublayer,
    /// Exactly one of the two MoE paths is built (`MinimaxM4Parallel::moe_path`).
    moe_mega: Option<MinimaxM4MegaMoeEpWorklet>,
    moe_ag: Option<MinimaxM4AgMoeEpWorklet>,
    aux_gather: Option<Op<RowAllGatherKernel>>,
    final_norm: Op<ResidualRmsNormKernel>,
    final_ag: Option<Op<RowAllGatherKernel>>,
    lm_head: Op<SingleGemmKernel>,
    batch_sharded_all_to_all: Option<Op<ElementwiseKernel>>,
    batch_sharded_sample: Op<ElementwiseKernel>,
    batch_sharded_gather: Option<Op<ElementwiseKernel>>,
    draft: Option<DraftStage>,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
    kv_cache_layout: KvCacheLayout,
}

/// The attention sublayer of a layer: TP heads (TP / DP arch) or owner
/// attention with TP projections (owner arch).
enum AttnSublayer {
    Cp(MinimaxM4AttnCpTpWorklet),
    Tp(MinimaxM4AttnTpWorklet),
    Owner(MinimaxM4AttnOwnerTpWorklet),
}

impl AttnSublayer {
    fn build(
        name: String,
        cfg: &MinimaxM4AttnTpWorkletConfig,
        layout: AttentionLayout,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        Ok(match layout {
            AttentionLayout::ContextParallel => Self::Cp(MinimaxM4AttnCpTpWorklet::build(name, cfg, bridge)?),
            AttentionLayout::RequestOwned => Self::Owner(MinimaxM4AttnOwnerTpWorklet::build(
                name, MinimaxM4AttnOwnerTpWorklet::resolve_config(cfg), bridge,
            )?),
            AttentionLayout::HeadParallel => Self::Tp(MinimaxM4AttnTpWorklet::build(
                name, MinimaxM4AttnTpWorklet::resolve_config(cfg), bridge,
            )?),
        })
    }

    fn compile(&self, b: &mut CostTreeBuilder) -> CostNode {
        match self {
            Self::Cp(_) => unreachable!("CP compiles across all ranks"),
            Self::Tp(w) => w.compile(b),
            Self::Owner(w) => w.compile(b),
        }
    }

    /// Whether this sublayer builds the step's paged-logits schedule leaf.
    fn builds_decode_metadata(&self) -> bool {
        match self {
            Self::Tp(w) => w.builds_decode_metadata(),
            Self::Cp(_) | Self::Owner(_) => unreachable!("only PP stages split the schedule off"),
        }
    }

    /// The paged-logits schedule leaf alone, under head-parallel attention
    /// (the PP stage layout); `None` for a sublayer that builds none.
    fn compile_decode_metadata(&self, b: &mut CostTreeBuilder) -> Option<CostNode> {
        match self {
            Self::Tp(w) => w.compile_decode_metadata(b),
            Self::Cp(_) | Self::Owner(_) => unreachable!("only PP stages split the schedule off"),
        }
    }

    fn eval_decode_metadata(&self, g: &GroupStep, ev: &mut Evaluator) {
        match self {
            Self::Tp(w) => w.eval_decode_metadata(&Self::tp_input(g), ev),
            Self::Cp(_) | Self::Owner(_) => unreachable!("only PP stages split the schedule off"),
        }
    }

    fn tp_input(g: &GroupStep) -> MinimaxM4AttnTpWorkletInput {
        MinimaxM4AttnTpWorkletInput {
            num_tokens: g.num_tokens,
            shard_tokens: g.shard_tokens,
            decode_kv_lens: g.decode_kv_lens.clone(),
            prefill_chunks: g.prefill_chunks.clone(),
        }
    }

    fn eval(&self, g: &GroupStep, ev: &mut Evaluator) {
        match self {
            Self::Cp(_) => unreachable!("CP evaluates across all ranks"),
            Self::Tp(w) => w.eval(&Self::tp_input(g), ev),
            Self::Owner(w) => w.eval(
                &MinimaxM4AttnOwnerTpWorkletInput {
                    owners: g.owners.clone(),
                },
                ev,
            ),
        }
    }
}

#[derive(Clone, Debug)]
struct GroupStep {
    num_tokens: u32,
    /// The busiest rank's residual rows (`cdiv(num_tokens, tp)`, or the
    /// largest owner's rows under owner attention).
    shard_tokens: u32,
    /// Residual rows per rank of the group (the collectives' split).
    per_rank_rows: Vec<u32>,
    /// Under owner attention: each member's own step (empty otherwise).
    owners: Vec<OwnerAttnInput>,
    decode_kv_lens: Vec<u32>,
    prefill_chunks: Vec<(u32, u32)>,
    logits_rows: u32,
    requests: u32,
    draft: DraftStep,
}

#[derive(Clone, Debug)]
struct MultiStep {
    cp_ranks: Vec<OwnerAttnInput>,
    broadcast_prefixes: Vec<u32>,
    groups: Vec<GroupStep>,
    /// Tokens on the busiest EP rank: `cdiv(max_g padded rows, tp)`.
    ep_rank_tokens: u32,
    /// Tokens on each EP rank (group-major, `tp` ranks per group).
    ep_per_rank_tokens: Vec<u32>,
}

pub fn build(
    name: String,
    model: &MinimaxM4ModelCfg,
    draft_cfg: &ErgoDsparkCfg,
    parallel: MinimaxM4Parallel,
    demand: &ExpertDemand,
    bridge: &PerfApiBridge,
) -> std::result::Result<MinimaxM4Model, BuildError> {
    let tp = u32::from(parallel.tp_size);
    let dp = u32::from(parallel.dp_size);
    if tp == 0 || dp == 0 {
        return Err(fit_failed(format!("tp_size ({tp}) and dp_size ({dp}) must be >= 1")));
    }
    let ep = tp * dp;
    let cp_prefill = parallel.attention_layout == AttentionLayout::ContextParallel;
    if cp_prefill && (ep != CP_RANKS as u32 || parallel.draft_tokens != 0) {
        return Err(fit_failed("context-parallel prefill needs eight target-only ranks".to_string()));
    }
    if parallel.indexer_split != IndexerSplit::Replicated
        && parallel.attention_layout != AttentionLayout::HeadParallel
    {
        return Err(fit_failed(
            "indexer_split applies to TP attention; owner and CP attention already run the \
             indexer on each rank's own rows"
                .to_string(),
        ));
    }
    for (what, v) in [
        ("num_attention_heads", model.num_attention_heads),
        ("intermediate_size", model.intermediate_size),
        ("vocab_size", model.vocab_size),
    ] {
        if v % tp != 0 {
            return Err(fit_failed(format!("{what} {v} must divide by TP {tp}")));
        }
    }
    if model.n_routed_experts % ep != 0 {
        return Err(fit_failed(format!(
            "n_routed_experts {} must divide by EP {ep}",
            model.n_routed_experts
        )));
    }
    if parallel.draft_tokens != 0 && parallel.draft_tokens != draft_cfg.block_size {
        return Err(fit_failed(format!(
            "draft_tokens must be zero for target-only decoding or {} for DSpark, got {}",
            draft_cfg.block_size, parallel.draft_tokens
        )));
    }
    let has_tp = tp > 1;
    let g = parallel.gpu_name.clone();
    let g = g.as_str();
    let b = parallel.backends.clone();
    let h = model.hidden_size;
    let group_budget = if cp_prefill {
        parallel.max_step_rows().div_ceil(dp)
    } else {
        parallel.max_step_rows()
    };
    let max_total = group_budget.div_ceil(tp) * tp;
    // A full CP chunk exchanges a balanced group total, even when that total
    // falls between the standard ragged-collective sweep points.
    let cp_totals: Vec<u32> = cp_prefill.then_some(max_total).into_iter().collect();
    let decode_q_len = parallel.draft_tokens + 1;

    // Prologue: BF16 vocab-parallel embedding, then its partial sums
    // reduce-scattered onto the residual shards.
    let pro = format!("{name}.prologue");
    let embed_lookup = atomic(&pro, "embed_lookup", ew(&b, g, 8 + 2 * h, 2 * h), ElementwiseKernel::build, bridge)?;
    let embed_rs = if has_tp {
        Some(atomic(
            &pro,
            "embed_rs",
            MoeEpReduceScatterKernelConfig {
                backends: b.sp_collective.clone(),
                gpu_name: g.to_string(),
                num_gpus: tp,
                hidden_size: h.into(),
                dtype: DType::Bf16,
                fabric: Fabric::Nvlink.as_str().to_string(),
                max_total_tokens: max_total,
                extra_total_tokens: cp_totals.clone(),
            },
            MoeEpReduceScatterKernel::build,
            bridge,
        )?)
    } else {
        None
    };

    let attn_cfg = MinimaxM4AttnTpWorkletConfig {
        gpu_name: g.to_string(),
        tp_size: tp,
        hidden_size: h,
        num_q_heads: model.num_attention_heads,
        head_dim: model.head_dim,
        rope_dim: model.qk_rope_head_dim,
        v_head_dim: model.v_head_dim,
        index_heads: model.index_n_heads,
        index_head_dim: model.index_head_dim,
        index_rope_dim: model.index_rope_head_dim,
        index_compress_ratio: model.index_compress_ratio,
        index_page_keys: INDEX_PAGE_KEYS,
        paged_metadata: false,
        max_model_len: parallel.max_model_len,
        select_block: model.sparse_block_size,
        select_top_k: model.sparse_topk_blocks,
        decode_q_len,
        max_total_tokens: max_total,
        fused_ag_min_rows: parallel.fused_ag_min_rows,
        fused_rs_min_rows: parallel.fused_rs_min_rows,
        gemm_backends: b.fp8_gemm.clone(),
        fused_ag_backends: b.fused_ag_gemm.clone(),
        fused_rs_backends: b.cute_gemm_rs.clone(),
        norm_backends: b.norm.clone(),
        sp_collective_backends: b.sp_collective.clone(),
        glue_backends: b.qk_glue.clone(),
        indexer_kv_backends: b.indexer_kv.clone(),
        indexer_logits_backends: b.indexer_logits.clone(),
        indexer_decode_logits_backends: b.indexer_decode_logits.clone(),
        indexer_block_max_backends: b.indexer_block_max.clone(),
        indexer_topk_backends: b.indexer_topk.clone(),
        indexer_elementwise_backends: b.indexer_elementwise.clone(),
        attn_decode_backends: b.sparse_attn_decode.clone(),
        attn_prefill_backends: b.sparse_attn_prefill.clone(),
        indexer_split: parallel.indexer_split,
    };
    // Layer 0 also builds the step's DeepGEMM paged-logits schedule, which
    // every layer's decode logits then reuse (same compressed-key counts).
    let layout = parallel.attention_layout;
    let layer0_attn = AttnSublayer::build(
        format!("{name}.layer_0.attn"),
        &MinimaxM4AttnTpWorkletConfig {
            paged_metadata: true,
            ..attn_cfg.clone()
        },
        layout,
        bridge,
    )?;
    let dense_attn = AttnSublayer::build(format!("{name}.dense_layers.attn"), &attn_cfg, layout, bridge)?;
    let mut dense_config = MinimaxM4DenseMlpTpWorklet::resolve_config(&MinimaxM4DenseMlpTpWorkletConfig {
        gpu_name: g.to_string(),
        tp_size: tp,
        hidden_size: h,
        intermediate_size: model.intermediate_size,
        max_total_tokens: max_total,
        fused_ag_min_rows: parallel.fused_ag_min_rows,
        fused_rs_min_rows: parallel.fused_rs_min_rows,
        gemm_backends: b.fp8_gemm.clone(),
        fused_ag_backends: b.fused_ag_gemm.clone(),
        fused_rs_backends: b.cute_gemm_rs.clone(),
        act_backends: b.act.clone(),
        sp_collective_backends: b.sp_collective.clone(),
    });
    if let Some(ag) = &mut dense_config.ag {
        ag.extra_total_tokens = cp_totals.clone();
    }
    if let Some(rs) = &mut dense_config.rs {
        rs.extra_total_tokens = cp_totals.clone();
    }
    let dense_mlp = MinimaxM4DenseMlpTpWorklet::build(
        format!("{name}.dense_layers.mlp"),
        dense_config,
        bridge,
    )?;
    let moe_attn = AttnSublayer::build(format!("{name}.moe_layers.attn"), &attn_cfg, layout, bridge)?;
    // Request-owned attention gathers projections across TP ranks, but the
    // expert path receives each owner's local rows before that gather.
    let ep_rank_budget = if layout == AttentionLayout::RequestOwned { parallel.max_step_rows() } else { max_total / tp };
    let moe_mega = (parallel.moe_path == MoePath::MegaMoe)
        .then(|| {
            MinimaxM4MegaMoeEpWorklet::build(
        format!("{name}.moe_layers.moe"),
        MinimaxM4MegaMoeEpWorklet::resolve_config(&MinimaxM4MegaMoeEpWorkletConfig {
            gpu_name: g.to_string(),
            ep_size: ep,
            hidden_size: h,
            moe_intermediate_size: model.moe_intermediate_size,
            num_experts: model.n_routed_experts,
            num_shared_experts: model.n_shared_experts,
            top_k: model.num_experts_per_tok,
            // DeepGEMM's bf16 mega gate asserts `scoring_func == "sqrtsoftplus"`
            // (csrc/apis/mega_gate.hpp:99, B200 warm run 26746). M4 scores with
            // sigmoid: priced as the sqrtsoftplus launch (same GEMM, top-k and
            // slot map; only the per-logit scoring op differs). Proxy.
            scoring_func: gate_scoring_proxy(&model.scoring_func),
            max_tokens_per_rank: ep_rank_budget,
            expert_demand: demand.clone(),
            placement: SlotPlacement::Contiguous,
            gate_backends: b.mega_gate.clone(),
            mega_moe_backends: b.mega_moe.clone(),
        }),
        bridge,
    )
        })
        .transpose()?;
    let moe_ag = (parallel.moe_path == MoePath::AgRs)
        .then(|| {
            MinimaxM4AgMoeEpWorklet::build(
                format!("{name}.moe_layers.moe"),
                MinimaxM4AgMoeEpWorklet::resolve_config(&MinimaxM4AgMoeEpWorkletConfig {
                    gpu_name: g.to_string(),
                    ep_size: ep,
                    hidden_size: h,
                    moe_intermediate_size: model.moe_intermediate_size,
                    num_experts: model.n_routed_experts,
                    num_shared_experts: model.n_shared_experts,
                    top_k: model.num_experts_per_tok,
                    gate_scoring_func: gate_scoring_proxy(&model.scoring_func),
                    max_tokens_per_rank: ep_rank_budget,
                    expert_demand: demand.clone(),
                    gate_backends: b.mega_gate.clone(),
                    dispatch_backends: b.ep_dispatch.clone(),
                    combine_backends: b.ep_combine.clone(),
                    moe_backends: b.fused_moe.clone(),
                    gemm_backends: b.fp8_gemm.clone(),
                    act_backends: b.act.clone(),
                }),
                bridge,
            )
        })
        .transpose()?;

    let aux_gather = if has_tp && parallel.draft_tokens > 0 {
        Some(atomic(
            &name,
            "aux_gather.row_all_gather",
            row_all_gather(&b, g, tp, h, max_total),
            RowAllGatherKernel::build,
            bridge,
        )?)
    } else {
        None
    };

    // Epilogue: final norm on the shard, gather, vocab-parallel LM head, then
    // batch-sharded sampling (all-to-all [L, V/tp] -> [L/tp, V], local
    // sampling, token-id gather), as Ergo's B300 path.
    let epi = format!("{name}.epilogue");
    let final_norm = atomic(
        &epi,
        "final_norm",
        ResidualRmsNormKernelConfig {
            backends: b.norm.clone(),
            gpu_name: g.to_string(),
            hidden: h.into(),
            dtype: DType::Bf16,
        },
        ResidualRmsNormKernel::build,
        bridge,
    )?;
    let final_ag = if has_tp {
        let mut config = row_all_gather(&b, g, tp, h, max_total);
        config.extra_total_tokens = cp_totals;
        Some(atomic(&epi, "final_ag", config, RowAllGatherKernel::build, bridge)?)
    } else {
        None
    };
    let vocab_shard = model.vocab_size / tp;
    let lm_head = atomic(
        &epi,
        "lm_head",
        SingleGemmKernelConfig {
            backends: b.bf16_gemm.clone(),
            gpu_name: g.to_string(),
            n: vocab_shard.into(),
            k: h.into(),
            dtype: DType::Bf16,
        },
        SingleGemmKernel::build,
        bridge,
    )?;
    let batch_sharded_all_to_all = if has_tp {
        Some(atomic(
            &epi,
            "batch_sharded_all_to_all",
            ew(&b, g, 2 * vocab_shard, 2 * vocab_shard),
            ElementwiseKernel::build,
            bridge,
        )?)
    } else {
        None
    };
    let batch_sharded_sample = atomic(
        &epi,
        "batch_sharded_sample",
        ElementwiseKernelConfig {
            backends: vec!["torch_vllm"],
            gpu_name: g.to_string(),
            input_bytes_per_token: (2 * model.vocab_size).into(),
            output_bytes_per_token: 8.into(),
        },
        ElementwiseKernel::build,
        bridge,
    )?;
    let batch_sharded_gather = if has_tp {
        Some(atomic(
            &epi,
            "batch_sharded_gather",
            ew(&b, g, 8 * (decode_q_len + 2), 8 * (decode_q_len + 2)),
            ElementwiseKernel::build,
            bridge,
        )?)
    } else {
        None
    };

    let draft = (parallel.draft_tokens > 0)
        .then(|| DraftStage::build(&name, draft_cfg, &parallel.draft_parallel(), bridge))
        .transpose()?;
    let mut kv_layout = kv_cache_layout(model, draft_cfg, parallel.attn_shards());

    if draft.is_none() {
        kv_layout.parts.retain(|part| part.model != ModelRole::Draft);
    }
    let prefix_broadcast = cp_prefill.then(|| atomic(&name, "prefix_broadcast",
        collective(g, CP_RANKS, FixedCollectiveOp::Broadcast), FixedCollectiveKernel::build, bridge)).transpose()?;
    let mut out = MinimaxM4Model {
        prefix_broadcast,
        index_compress_ratio: model.index_compress_ratio,
        name,
        parallel,
        num_dense_layers: model.num_dense_layers(),
        num_moe_layers: model.num_moe_layers(),
        num_aux_layers: draft_cfg.num_aux_layers,
        embed_lookup,
        embed_rs,
        layer0_attn,
        dense_attn,
        dense_mlp,
        moe_attn,
        moe_mega,
        moe_ag,
        aux_gather,
        final_norm,
        final_ag,
        lm_head,
        batch_sharded_all_to_all,
        batch_sharded_sample,
        batch_sharded_gather,
        draft,
        cost_flat: Vec::new(),
        n_slots: 0,
        kv_cache_layout: kv_layout,
    };
    let tree = out.cost_tree();
    out.n_slots = tree.n_slots();
    out.cost_flat = tree.flatten();
    Ok(out)
}

/// One projection group's step from its owners' own steps: the group gathers
/// every owner's rows (collectives split by owner), runs the group-wide
/// leaves (GEMMs, LM head, draft) on their union, and keeps each owner's
/// attention inputs for the owner core.
fn merge_owner_steps(owners: &[GroupStep]) -> GroupStep {
    let requests: u32 = owners.iter().map(|o| o.requests).sum();
    let ctx_weighted: u64 = owners
        .iter()
        .map(|o| u64::from(o.draft.mean_context) * u64::from(o.requests))
        .sum();
    GroupStep {
        num_tokens: owners.iter().map(|o| o.num_tokens).sum(),
        shard_tokens: owners.iter().map(|o| o.num_tokens).max().unwrap_or(0),
        per_rank_rows: owners.iter().map(|o| o.num_tokens).collect(),
        owners: owners
            .iter()
            .map(|o| OwnerAttnInput {
                rows: o.num_tokens,
                decode_kv_lens: o.decode_kv_lens.clone(),
                prefill_chunks: o.prefill_chunks.clone(),
            })
            .collect(),
        decode_kv_lens: owners.iter().flat_map(|o| o.decode_kv_lens.iter().copied()).collect(),
        prefill_chunks: owners.iter().flat_map(|o| o.prefill_chunks.iter().copied()).collect(),
        logits_rows: owners.iter().map(|o| o.logits_rows).sum(),
        requests,
        draft: DraftStep {
            requests,
            context_rows: owners.iter().map(|o| o.draft.context_rows).sum(),
            mean_context: if requests == 0 {
                0
            } else {
                (ctx_weighted / u64::from(requests)) as u32
            },
        },
    }
}

impl MinimaxM4Model {
    /// One copy per attention DP group, maxed (the groups run concurrently).
    fn dp_max(
        &self,
        b: &mut CostTreeBuilder,
        mut f: impl FnMut(&mut CostTreeBuilder) -> CostNode,
    ) -> CostNode {
        if self.parallel.dp_size == 1 {
            f(b)
        } else {
            let children = (0..self.parallel.dp_size).map(|_| f(b)).collect();
            CostNode::Max {
                overlap: 1.0,
                children,
            }
        }
    }

    fn compile_attn(&self, attn: &AttnSublayer, b: &mut CostTreeBuilder) -> CostNode {
        match attn {
            AttnSublayer::Cp(w) => w.compile(b),
            _ => self.dp_max(b, |b| attn.compile(b)),
        }
    }

    fn eval_attn(&self, attn: &AttnSublayer, step: &MultiStep, ev: &mut Evaluator) {
        match attn {
            AttnSublayer::Cp(w) => w.eval(&step.cp_ranks, ev),
            _ => { for g in &step.groups { attn.eval(g, ev); } }
        }
    }

    pub fn cost_tree(&self) -> CostTree {
        let mut b = CostTreeBuilder::new();
        let broadcast = self.prefix_broadcast.as_ref().map(|op| op.compile(&mut b));
        let prologue = self.dp_max(&mut b, |b| {
            let mut ch = vec![self.embed_lookup.compile(b)];
            if let Some(rs) = &self.embed_rs {
                ch.push(rs.compile(b));
            }
            CostNode::Labeled {
                label: "prologue".to_string(),
                child: Box::new(CostNode::Sum(ch)),
            }
        });
        let layer_0 = CostNode::Labeled {
            label: "layer_0 [MSA2 + paged-logits schedule + SwiGLU FP8]".to_string(),
            child: Box::new(CostNode::Sum(vec![
                self.compile_attn(&self.layer0_attn, &mut b),
                self.dp_max(&mut b, |b| self.dense_mlp.compile(b)),
            ])),
        };
        let dense_layers = CostNode::Labeled {
            label: format!("dense_layers [x{} MSA2 + SwiGLU FP8]", self.num_dense_layers - 1),
            child: Box::new(CostNode::Scale {
                n: self.num_dense_layers - 1,
                child: Box::new(CostNode::Sum(vec![
                    self.compile_attn(&self.dense_attn, &mut b),
                    self.dp_max(&mut b, |b| self.dense_mlp.compile(b)),
                ])),
            }),
        };
        let moe_layers = CostNode::Labeled {
            label: format!(
                "moe_layers [x{} MSA2 + {}]",
                self.num_moe_layers,
                if self.moe_mega.is_some() { "MegaMoE" } else { "AG + MXFP4 MoE + RS" }
            ),
            child: Box::new(CostNode::Scale {
                n: self.num_moe_layers,
                child: Box::new(CostNode::Sum(vec![
                    self.compile_attn(&self.moe_attn, &mut b),
                    match (&self.moe_mega, &self.moe_ag) {
                        (Some(m), _) => m.compile(&mut b),
                        (None, Some(a)) => a.compile(&mut b),
                        (None, None) => unreachable!("one MoE path is built"),
                    },
                ])),
            }),
        };
        let mut top: Vec<_> = broadcast.into_iter().collect();
        top.extend([prologue, layer_0, dense_layers, moe_layers]);
        if let Some(aux) = &self.aux_gather {
            top.push(self.dp_max(&mut b, |b| CostNode::Labeled {
                label: format!("aux_gather [x{} DSpark target layers]", self.num_aux_layers),
                child: Box::new(CostNode::Scale {
                    n: self.num_aux_layers,
                    child: Box::new(aux.compile(b)),
                }),
            }));
        }
        top.push(self.dp_max(&mut b, |b| {
            let mut ch = vec![self.final_norm.compile(b)];
            if let Some(ag) = &self.final_ag {
                ch.push(ag.compile(b));
            }
            ch.push(self.lm_head.compile(b));
            if let Some(a2a) = &self.batch_sharded_all_to_all {
                ch.push(a2a.compile(b));
            }
            ch.push(self.batch_sharded_sample.compile(b));
            if let Some(gather) = &self.batch_sharded_gather {
                ch.push(gather.compile(b));
            }
            CostNode::Labeled {
                label: "epilogue [batch-sharded sampling]".to_string(),
                child: Box::new(CostNode::Sum(ch)),
            }
        }));
        if let Some(draft) = &self.draft {
            top.push(self.dp_max(&mut b, |b| draft.compile(b)));
        }
        b.finish(CostNode::Labeled {
            label: format!(
                "{} (MinimaxM4Model) [TP{} x DP{} attention / EP{} {:?}; verify width {}]",
                self.name,
                self.parallel.tp_size,
                self.parallel.dp_size,
                self.parallel.ep_size(),
                self.parallel.moe_path,
                self.parallel.draft_tokens + 1
            ),
            child: Box::new(CostNode::Sum(top)),
        })
    }

    fn normalize(&self, input: &SpeculativeArchInput) -> std::result::Result<MultiStep, String> {
        let tp = u32::from(self.parallel.tp_size);
        let dp = usize::from(self.parallel.dp_size);
        if input.draft_tokens != self.parallel.draft_tokens {
            return Err(format!(
                "built for {} draft tokens, got {}",
                self.parallel.draft_tokens, input.draft_tokens
            ));
        }
        let owner = self.parallel.attention_layout == AttentionLayout::RequestOwned;
        let expected = usize::from(self.parallel.attn_owner_groups());
        if input.groups.len() != expected {
            return Err(format!(
                "expected {expected} attention DP group(s), got {}",
                input.groups.len()
            ));
        }
        // Under owner attention each input group is one rank's own step.
        let row_div = if owner { 1 } else { tp };
        let decode_q_len = 1 + self.parallel.draft_tokens;
        let mut groups = Vec::with_capacity(expected);
        let mut max_raw = 0u32;
        for group in &input.groups {
            let mut ctx_sum = 0u64;
            let mut prefill_tokens = 0u32;
            for &(prefix, append) in &group.prefill_chunk_pairs {
                if append == 0 {
                    return Err("a prefill chunk appends no tokens".into());
                }
                let context = prefix + append;
                if context > self.parallel.max_model_len {
                    return Err(format!("prefill context {context} exceeds max_model_len"));
                }
                prefill_tokens += append;
                ctx_sum += u64::from(context);
            }
            let (prefill_chunks, short_appends) = split_short_appends(&group.prefill_chunk_pairs);
            let mut decode_kv_lens =
                Vec::with_capacity(group.decode_requests.len() + short_appends.len());
            let mut decode_rows = 0u32;
            for d in &group.decode_requests {
                if d.kv_len == 0 || d.kv_len > self.parallel.max_model_len {
                    return Err(format!("decode context {} out of range", d.kv_len));
                }
                decode_kv_lens.push(d.kv_len);
                decode_rows += d.query_len;
                ctx_sum += u64::from(d.kv_len);
            }
            decode_kv_lens.extend(short_appends.into_iter().map(|ctx| ctx.max(decode_q_len)));
            let raw_tokens = prefill_tokens + decode_rows;
            if raw_tokens != group.batch_tokens {
                return Err(format!(
                    "batch_tokens {} != prefill+decode rows {raw_tokens}",
                    group.batch_tokens
                ));
            }
            max_raw = max_raw.max(raw_tokens);
            let num_tokens = graph_padded(&self.parallel.cudagraph_capture_sizes, raw_tokens);
            let requests = group.request_count();
            let mean_context = if requests == 0 {
                0
            } else {
                (ctx_sum / u64::from(requests)) as u32
            };
            let shard_tokens = num_tokens.div_ceil(row_div);
            groups.push(GroupStep {
                num_tokens,
                shard_tokens,
                per_rank_rows: vec![shard_tokens; row_div as usize],
                owners: Vec::new(),
                decode_kv_lens,
                prefill_chunks,
                logits_rows: decode_rows + group.prefill_chunk_pairs.len() as u32,
                requests,
                draft: DraftStep {
                    requests,
                    context_rows: raw_tokens,
                    mean_context,
                },
            });
        }
        if max_raw == 0 {
            return Err("an iteration must carry at least one token".into());
        }
        if owner {
            // Each projection group gathers its `tp` owners; the busiest EP
            // rank holds the largest owner's padded rows.
            let ep_rank_tokens = groups.iter().map(|g| g.num_tokens).max().unwrap_or(0);
            let ep_per_rank_tokens = groups.iter().map(|g| g.num_tokens).collect();
            let groups = groups.chunks(tp as usize).map(merge_owner_steps).collect();
            debug_assert_eq!(dp, expected / tp as usize);
            return Ok(MultiStep {
                cp_ranks: Vec::new(), broadcast_prefixes: Vec::new(),
                groups,
                ep_rank_tokens,
                ep_per_rank_tokens,
            });
        }
        let ep_pad = graph_padded(&self.parallel.cudagraph_capture_sizes, max_raw);
        let ep_per_rank_tokens = groups
            .iter()
            .flat_map(|g| std::iter::repeat(g.shard_tokens).take(tp as usize))
            .collect();
        Ok(MultiStep {
            cp_ranks: Vec::new(), broadcast_prefixes: Vec::new(),
            groups,
            ep_rank_tokens: ep_pad.div_ceil(tp),
            ep_per_rank_tokens,
        })
    }

    fn eval_step(&self, step: MultiStep, ev: &mut Evaluator) {
        // Single-process study audit (all steps, including mixed first-token steps).
        // Every active resident request fits the per-group token budget in this sweep.
        static AUDIT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static PEAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        static EP_PEAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if *AUDIT.get_or_init(|| std::env::var_os("M4_SCALE_AUDIT").is_some()) {
            use std::sync::atomic::Ordering;
            if step.ep_rank_tokens > EP_PEAK.fetch_max(step.ep_rank_tokens, Ordering::Relaxed) {
                eprintln!("expert_input_peak={}", step.ep_rank_tokens);
            }
            let n = step.groups.iter().map(|g| g.requests).max().unwrap_or(0);
            if n > PEAK.fetch_max(n, Ordering::Relaxed) {
                eprintln!("projection_group_peak={n}");
            }
        }

        if let Some(op) = &self.prefix_broadcast {
            let mut total = LeafMetrics::ZERO;
            let mut bytes = 0;
            for &tokens in &step.broadcast_prefixes {
                let bytes_per_peer = self.kv_cache_layout.parts.iter()
                    .map(|p| p.one_copy_bytes_at(u64::from(tokens))).sum();
                total.add_fanin(op.kernel.eval(&FixedCollectiveKernelInput { bytes_per_peer }));
                bytes += bytes_per_peer;
            }
            ev.push(total, || FixedCollectiveKernelInput { bytes_per_peer: bytes }.into());
        }
        let tp = u32::from(self.parallel.tp_size);
        let sp_coll = |g: &GroupStep| MoeEpCollectiveKernelInput {
            per_rank_tokens: g.per_rank_rows.clone(),
        };
        for g in &step.groups {
            let zero = g.num_tokens == 0;
            push(&self.embed_lookup, ElementwiseKernelInput { num_tokens: g.num_tokens }, zero, ev);
            if let Some(rs) = &self.embed_rs {
                push(rs, sp_coll(g), zero, ev);
            }
        }
        let mlp_inputs: Vec<MinimaxM4DenseMlpTpWorkletInput> = step
            .groups
            .iter()
            .map(|g| MinimaxM4DenseMlpTpWorkletInput {
                num_tokens: g.num_tokens,
                shard_tokens: g.shard_tokens,
            })
            .collect();
        for attn in [&self.layer0_attn, &self.dense_attn] {
            self.eval_attn(attn, &step, ev);
            for m in &mlp_inputs {
                self.dense_mlp.eval(m, ev);
            }
        }
        self.eval_attn(&self.moe_attn, &step, ev);
        if let Some(m) = &self.moe_mega {
            m.eval(
                &MinimaxM4MegaMoeEpWorkletInput {
                    rank_tokens: step.ep_rank_tokens,
                },
                ev,
            );
        }
        if let Some(a) = &self.moe_ag {
            a.eval(
                &MinimaxM4AgMoeEpWorkletInput {
                    per_rank_tokens: step.ep_per_rank_tokens.clone(),
                },
                ev,
            );
        }
        if let Some(aux) = &self.aux_gather {
            for g in &step.groups {
                push(aux, sp_coll(g), g.num_tokens == 0, ev);
            }
        }
        for g in &step.groups {
            push(
                &self.final_norm,
                ResidualRmsNormKernelInput { m: g.shard_tokens },
                g.shard_tokens == 0,
                ev,
            );
            if let Some(ag) = &self.final_ag {
                push(ag, sp_coll(g), g.num_tokens == 0, ev);
            }
            let l = g.logits_rows;
            let zero_l = l == 0;
            let local_r = if zero_l { 0 } else { g.requests.div_ceil(tp).max(1) };
            push(&self.lm_head, SingleGemmKernelInput { m: l }, zero_l, ev);
            if let Some(a2a) = &self.batch_sharded_all_to_all {
                push(a2a, ElementwiseKernelInput { num_tokens: l }, zero_l, ev);
            }
            push(
                &self.batch_sharded_sample,
                ElementwiseKernelInput {
                    num_tokens: l.div_ceil(tp),
                },
                zero_l,
                ev,
            );
            if let Some(gather) = &self.batch_sharded_gather {
                push(gather, ElementwiseKernelInput { num_tokens: local_r }, zero_l, ev);
            }
        }
        if let Some(draft) = &self.draft {
            for group in &step.groups {
                draft.eval(&group.draft, ev);
            }
        }
    }

    fn eval_checked(
        &self,
        step: MultiStep,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        slots.clear();
        slots.resize(self.n_slots, LeafMetrics::ZERO);
        let mut ev = match inputs {
            Some(inputs) => Evaluator::with_inputs(slots, inputs),
            None => Evaluator::new(slots),
        };
        self.eval_step(step, &mut ev);
        assert_eq!(ev.filled(), self.n_slots, "eval must fill every compiled slot");
        drop(ev);
        CostTree::aggregate(&self.cost_flat, slots, scratch)
    }
}

impl SpeculativeUnifiedModel for MinimaxM4Model {
    fn check_input(&self, batch: &SpeculativeArchInput) -> std::result::Result<(), String> {
        self.normalize(batch).map(|_| ())
    }

    fn eval_speculative_iter(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        let step = self
            .normalize(batch)
            .unwrap_or_else(|reason| panic!("invalid MinimaxM4Model input: {reason}"));
        self.eval_checked(step, slots, scratch, None)
    }

    fn eval_speculative_iter_with_inputs(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        inputs.clear();
        let step = self
            .normalize(batch)
            .unwrap_or_else(|reason| panic!("invalid MinimaxM4Model input: {reason}"));
        let total = self.eval_checked(step, slots, scratch, Some(inputs));
        assert_eq!(inputs.len(), self.n_slots, "slot inputs must align with compiled slots");
        total
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.cost_tree().manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn max_model_len(&self) -> u32 {
        self.parallel.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        self.parallel.ep_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.parallel.attn_owner_groups()
    }

    fn num_attn_shards(&self) -> u16 {
        self.parallel.attn_shards()
    }

    fn drafting_slots_per_request(&self) -> u32 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::contract::{SpeculativeArchGroupInput, SpeculativeDecodeInput};
    use crate::timing::routing::RoutingDistribution;

    fn repo_root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    fn load_target() -> MinimaxM4ModelCfg {
        MinimaxM4ModelCfg::from_json(&repo_root().join("model/config/minimax_m4.json")).unwrap()
    }

    fn load_draft() -> ErgoDsparkCfg {
        ErgoDsparkCfg::from_json(&repo_root().join("model/config/minimax_m4_dspark.json")).unwrap()
    }

    fn parallel(tp: u16, dp: u16) -> MinimaxM4Parallel {
        MinimaxM4Parallel {
            tp_size: tp,
            dp_size: dp,
            gpu_name: "NVIDIA B300".to_string(),
            max_model_len: 262_144,
            max_batch_tokens: 8192,
            cudagraph_capture_sizes: vec![],
            draft_tokens: 8,
            fused_ag_min_rows: u32::MAX,
            fused_rs_min_rows: u32::MAX,
            moe_path: MoePath::AgRs,
            attention_layout: AttentionLayout::HeadParallel,
            draft_nccl_all_reduce: false,
            indexer_split: IndexerSplit::Replicated,
            backends: MinimaxM4Backends::default(),
        }
    }

    fn build_with(p: MinimaxM4Parallel) -> MinimaxM4Model {
        let m = load_target();
        let d = load_draft();
        let routing = RoutingDistribution::uniform(m.n_routed_experts);
        let demand = ExpertDemand::popularity(&routing, m.num_moe_layers());
        let bridge = PerfApiBridge::structure_only();
        build(format!("m4_tp{}_dp{}", p.tp_size, p.dp_size), &m, &d, p, &demand, &bridge).unwrap()
    }

    fn build_model(tp: u16, dp: u16) -> MinimaxM4Model {
        build_with(parallel(tp, dp))
    }

    fn build_model_with(tp: u16, dp: u16, moe_path: MoePath) -> MinimaxM4Model {
        build_with(MinimaxM4Parallel { moe_path, ..parallel(tp, dp) })
    }

    fn build_owner(g: u16) -> MinimaxM4Model {
        build_with(MinimaxM4Parallel {
            attention_layout: AttentionLayout::RequestOwned,
            ..parallel(g, 8 / g)
        })
    }

    #[test]
    fn cp_prefill_costs_row_owners_replication_and_projection_exchanges() {
        use crate::arch::contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
        for width in [1, 2, 4, 8] {
            let model = MinimaxM4TargetModel(build_with(MinimaxM4Parallel {
                draft_tokens: 0, attention_layout: AttentionLayout::ContextParallel,
                ..parallel(width, 8 / width)
            }));
            assert_eq!(model.num_attn_dp_groups(), 1);
            assert_eq!(model.num_attn_shards(), 8);
            let layout = model.kv_cache_layout();
            assert_eq!(layout.parts.len(), 2);
            layout.check_placement(8).unwrap();
            let mut batch = UnifiedArchInput {
                groups: vec![ArchGroupInput {
                    prefill_chunk_pairs: vec![(65_536, 8192)], batch_tokens: 8192,
                    prefill_tokens: 8192, ..Default::default()
                }],
                cp_prefix_broadcast_tokens: vec![65_536],
                ..Default::default()
            };
            let manifest = model.cost_log_manifest();
            for first in [true, false] {
                if !first { batch.cp_prefix_broadcast_tokens.clear(); }
                let mut inputs = Vec::new();
                model.eval_iter_with_inputs(&batch, &mut Vec::new(), &mut Vec::new(), &mut inputs);
                assert_eq!(inputs.len(), manifest.slots.len());
                let packed = |suffix: &str| -> Vec<u64> {
                    manifest.slots.iter().zip(&inputs).filter(|(s,_)| s.name.ends_with(suffix))
                        .map(|(_,i)| match i {
                            SlotInput::FixedCollective(args) => args.bytes_per_peer,
                            _ => panic!("wrong CP collective input"),
                        }).collect()
                };
                assert_eq!(packed(".prefix_broadcast"), [if first { 65_536 * 18_564 } else { 0 }]);
                assert_eq!(packed(".new_kv_all_gather"), [1024 * 273; 3]);
                for (leg, dim) in [(".q_to_rows", 256), (".o_to_heads", 192)] {
                    let calls = if width == 1 { 0 } else { 3 * 8 / width };
                    assert_eq!(packed(leg), vec![1024 * (128 / u64::from(width)) * dim; calls.into()]);
                }
                let mut ranges: Vec<_> = manifest.slots.iter().zip(&inputs)
                    .filter(|(s, _)| s.name.ends_with("layer_0.attn.attn_prefill"))
                    .map(|(s,i)| {
                        assert_eq!(s.kernel_config["num_q_heads"]["value"], 128);
                        match i {
                            SlotInput::SparseSharedKvMqaAttention(x) => (x.context_len, x.num_rows),
                            _ => panic!("wrong CP attention input"),
                        }
                    }).collect();
                ranges.sort();
                assert_eq!(ranges, (1..=8).map(|i| (65_536 + i*1024, 1024)).collect::<Vec<_>>());
            }

            batch.groups[0].prefill_chunk_pairs = vec![(7, 17), (8, 1), (123, 3)];
            batch.groups[0].prefill_tokens = 21;
            batch.groups[0].batch_tokens = 21;
            let mut inputs = Vec::new();
            model.eval_iter_with_inputs(&batch, &mut Vec::new(), &mut Vec::new(), &mut inputs);
            assert_eq!(inputs.len(), manifest.slots.len());
            batch.cp_prefix_broadcast_tokens.push(99);
            assert!(model.check_input(&batch).is_err());
        }
    }

    #[test]
    fn config_reproduces_the_reports_parameter_counts() {
        let m = load_target();
        assert_eq!((m.num_dense_layers(), m.num_moe_layers()), (4, 64));
        // Report: 2.74T total, 66B active (dense intermediate 18432 ASSUMED to fit it).
        let total = m.total_params() as f64 / 1e12;
        let active = m.active_params() as f64 / 1e9;
        assert!((total - 2.74).abs() < 0.01, "total {total:.3}T");
        assert!((active - 66.0).abs() < 0.5, "active {active:.2}B");
        let d = load_draft();
        assert_eq!((d.num_hidden_layers, d.hidden_size, d.block_size, d.num_aux_layers), (5, 7168, 8, 5));
    }

    #[test]
    fn weights_fit_eight_b300_but_not_eight_b200() {
        let m = load_target();
        let d = load_draft();
        let gb = 1e9;
        let tp8 = (m.per_gpu_weight_bytes(8, 8) + d.per_gpu_weight_bytes(8)) as f64 / gb;
        let dp8 = (m.per_gpu_weight_bytes(1, 8) + d.per_gpu_weight_bytes(1)) as f64 / gb;
        assert!(tp8 > 180.0 && tp8 < 230.0, "TP8 weights {tp8:.1} GB/GPU");
        assert!(dp8 > tp8 && dp8 < 260.0, "DP8 weights {dp8:.1} GB/GPU");
        assert!(tp8 > 180.0, "routed experts alone exceed a B200's HBM");
        // Owner attention keeps the TP weights of its projection group.
        let g4 = (m.per_gpu_weight_bytes(4, 8) + d.per_gpu_weight_bytes(4)) as f64 / gb;
        println!("weights GB/GPU: tp8 {tp8:.2} owner-g4 {g4:.2} dp8 {dp8:.2}");
        assert!(g4 > tp8 && g4 < dp8, "projection group 4: {g4:.1} GB/GPU");
    }

    #[test]
    fn kv_layout_replicates_the_shared_vector_and_indexer_on_tp_ranks() {
        let m = load_target();
        let d = load_draft();
        let tp8 = kv_cache_layout(&m, &d, 8);
        tp8.check_placement(8).unwrap();
        tp8.validate().unwrap();
        assert_eq!(tp8.parts[0].name, "msa2_kv");
        assert_eq!(tp8.parts[0].per_gpu_bytes_per_entry(), 68.0 * 256.0);
        assert_eq!(tp8.parts[1].name, "msa2_index");
        assert_eq!(tp8.parts[1].per_gpu_bytes_per_entry(), 68.0 * 68.0);
        // draft KV is sharded (8 KV heads / TP8) and kept out of the shared pool
        assert_eq!(tp8.parts[2].per_gpu_bytes_per_entry(), 5.0 * 2.0 * 128.0 * 2.0);
        assert_eq!(tp8.parts[2].overhead.stored_in, PartStorage::OwnPool);
        let dp = kv_cache_layout(&m, &d, 1);
        dp.check_placement(1).unwrap();
        assert_eq!(dp.parts[0].per_gpu_bytes_per_entry(), 68.0 * 256.0);
    }

    #[test]
    fn pp8_owns_all_layers_once_and_rejects_decode() {
        use crate::arch::contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
        let cfg = load_target();
        let target = build_with(MinimaxM4Parallel {
            draft_tokens: 0,
            moe_path: MoePath::MegaMoe,
            ..parallel(1, 1)
        });
        let pp = pp::Pipeline::new(target, &cfg, 8).unwrap();
        assert_eq!(pp.activation_bytes_per_token(), 43008);
        assert_eq!(pp.pipeline_kv_shares().unique.per_token_bytes(), 18564);
        assert_eq!(pp.pipeline_kv_cache_layout().per_token_bytes(), 2457);
        let chunk = UnifiedArchInput {
            groups: vec![ArchGroupInput { batch_tokens: 513, prefill_tokens: 513,
                prefill_chunk_pairs: vec![(65536, 512), (4096, 1)], ..Default::default() }],
            ..Default::default()
        };
        for (index, stage) in pp.stages().iter().enumerate() {
            let bpt = if index < 4 { 2457 } else { 2184 };
            assert_eq!(stage.kv_cache_layout().per_token_bytes(), bpt);
            assert_eq!(stage.gpus_per_replica(), 1);
            let mut inputs = Vec::new();
            stage.eval_iter_with_inputs(&chunk, &mut Vec::new(), &mut Vec::new(), &mut inputs);
            let manifest = stage.cost_log_manifest();
            assert_eq!(inputs.len(), manifest.slots.len());
            let text = serde_json::to_string(&manifest).unwrap();
            assert_eq!(text.contains("embed_lookup"), index == 0);
            assert_eq!(text.contains("epilogue.lm_head"), index == 7);
            assert!(!text.contains("reduce_scatter"));
        }
        let mut decode = chunk;
        decode.groups[0].decode_tokens = 1;
        assert!(pp.whole.check_input(&decode).is_err());
    }

    /// Every stage's manifest and slot inputs for a fixed set of microbatches,
    /// under the structure-only bridge: the stage trees and what each leaf is
    /// priced at, independent of any profile DB.
    fn pp_stage_dump(pp: &pp::Pipeline) -> String {
        use crate::arch::contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
        let batch = |pairs: Vec<(u32, u32)>| {
            let rows = pairs.iter().map(|p| p.1).sum();
            UnifiedArchInput {
                groups: vec![ArchGroupInput {
                    batch_tokens: rows,
                    prefill_tokens: rows,
                    prefill_chunk_pairs: pairs,
                    ..Default::default()
                }],
                ..Default::default()
            }
        };
        let batches = [
            batch(vec![(65536, 512), (4096, 1)]),
            batch(vec![(0, 8192)]),
            batch(vec![(0, 3000), (1000, 2000), (5000, 100), (0, 1), (200_000, 777)]),
        ];
        let mut out = Vec::new();
        for stage in pp.stages().iter().map(|s| &**s).chain([&pp.whole]) {
            let mut runs = Vec::new();
            for b in &batches {
                let mut inputs = Vec::new();
                stage.eval_iter_with_inputs(b, &mut Vec::new(), &mut Vec::new(), &mut inputs);
                runs.push(serde_json::to_value(&inputs).unwrap());
            }
            out.push(serde_json::json!({
                "manifest": stage.cost_log_manifest(),
                "inputs": runs,
                "kv_per_token": stage.kv_cache_layout().per_token_bytes(),
            }));
        }
        serde_json::to_string_pretty(&out).unwrap()
    }

    /// [`pp_stage_dump`] of the pure-PP PP8 stages, recorded on d91e2e55
    /// (before DP stages existed): FNV-1a 64 and byte length.
    const PP8_DP1_STAGES: &str = "1f5217a298f26335 10689009";

    /// `dp_size` 1 is pure PP: every stage's tree and leaf inputs match the
    /// pure-PP stages (one GPU, all experts) recorded before DP stages existed.
    #[test]
    fn pp_at_dp1_reproduces_pure_pp_stages() {
        let cfg = load_target();
        let target = build_with(MinimaxM4Parallel {
            draft_tokens: 0,
            moe_path: MoePath::MegaMoe,
            ..parallel(1, 1)
        });
        let pp = pp::Pipeline::new(target, &cfg, 8).unwrap();
        let dump = pp_stage_dump(&pp);
        // FNV-1a over the dump: the 10 MB reference itself is not checked in.
        let fnv = dump.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        });
        let got = format!("{fnv:016x} {}", dump.len());
        if std::env::var_os("M4_PP_WRITE_REFERENCE").is_some() {
            println!("PP8_DP1_REFERENCE {got}");
        }
        assert_eq!(got, PP8_DP1_STAGES, "PP8 dp1 stage trees or leaf inputs drifted");
    }

    /// PP x DP stages: each stage spans `dp` GPUs (the pipeline eight) as `dp`
    /// attention-DP ranks, its MegaMoE is one EP=`dp` leaf over all 384
    /// experts, per-rank sections are `dp` wide, and the stage takes one group
    /// per rank (the head's partitions), each rank holding the stage layout.
    #[test]
    fn pp_dp_stages_span_dp_gpus_with_ep_dp_megamoe() {
        use crate::arch::contract::{ArchGroupInput, IterwiseUnifiedModel, UnifiedArchInput};
        let cfg = load_target();
        let group = |pairs: &[(u32, u32)]| {
            let rows = pairs.iter().map(|p| p.1).sum();
            ArchGroupInput {
                batch_tokens: rows,
                prefill_tokens: rows,
                prefill_chunk_pairs: pairs.to_vec(),
                ..Default::default()
            }
        };
        let batch = |groups: Vec<ArchGroupInput>| UnifiedArchInput {
            groups,
            ..Default::default()
        };
        let pure = pp::Pipeline::new(
            build_with(MinimaxM4Parallel {
                draft_tokens: 0,
                moe_path: MoePath::MegaMoe,
                ..parallel(1, 1)
            }),
            &cfg,
            8,
        )
        .unwrap();
        for (pp_size, dp) in [(8u16, 1u16), (4, 2), (2, 4)] {
            let target = build_with(MinimaxM4Parallel {
                draft_tokens: 0,
                moe_path: MoePath::MegaMoe,
                ..parallel(1, dp)
            });
            let pp = pp::Pipeline::new(target, &cfg, pp_size).unwrap();
            assert_eq!(pp.whole.gpus_per_replica(), 8);
            assert_eq!(pp.stages().len(), usize::from(pp_size));
            // The head's per-rank groups; the busiest rank carries 3000 rows
            // at dp 2 and 4, all 6000 at dp 1.
            let (input, busiest): (_, u64) = match dp {
                1 => (batch(vec![group(&[(0, 1000), (512, 3000), (0, 2000)])]), 6000),
                2 => (batch(vec![group(&[(512, 3000)]), group(&[(0, 1000), (0, 2000)])]), 3000),
                _ => (
                    batch(vec![
                        group(&[(512, 3000)]),
                        group(&[(0, 2000)]),
                        group(&[(0, 1000)]),
                        group(&[]),
                    ]),
                    3000,
                ),
            };
            for stage in pp.stages() {
                assert_eq!(stage.gpus_per_replica(), dp);
                assert_eq!(stage.num_attn_dp_groups(), dp);
                assert_eq!(stage.num_attn_shards(), 1);
                stage.kv_cache_layout().check_placement(1).unwrap();
                if dp > 1 {
                    // One group for the whole stage is not a per-rank input.
                    assert!(stage.check_input(&batch(vec![group(&[(0, 100)])])).is_err());
                }
                let manifest = stage.cost_log_manifest();
                let mega: Vec<_> = manifest.slots.iter().filter(|s| s.kind == "mega_moe").collect();
                assert!(!mega.is_empty());
                for slot in &mega {
                    assert_eq!(slot.kernel_config["ep_size"], u32::from(dp));
                    assert_eq!(slot.kernel_config["num_experts"], 384);
                }
                let attn = manifest.slots.iter().filter(|s| s.kind == "sparse_shared_kv_mqa_attention").count();
                assert!(attn > 0 && attn % usize::from(dp) == 0, "attention is per rank");
                let mut inputs = Vec::new();
                stage.eval_iter_with_inputs(&input, &mut Vec::new(), &mut Vec::new(), &mut inputs);
                assert_eq!(inputs.len(), manifest.slots.len());
                for (slot, slot_input) in manifest.slots.iter().zip(&inputs) {
                    if slot.kind == "mega_moe" {
                        let value = serde_json::to_value(slot_input).unwrap();
                        assert_eq!(value["num_tokens"], busiest, "EP synchronizes at the busiest rank");
                    }
                }
                assert_eq!(
                    stage.pipeline_send_bytes(&input),
                    Some(busiest * u64::from(dp) * pp.activation_bytes_per_token())
                );
            }
            // Each rank's KV per token is the pure-PP stage's at the same layers.
            if pp_size == 8 {
                for (a, b) in pp.stages().iter().zip(pure.stages()) {
                    assert_eq!(a.kv_cache_layout().per_token_bytes(), b.kv_cache_layout().per_token_bytes());
                }
            }
        }
    }

    fn spec_input(dp: usize, decodes: u32, kv: u32, prefill: Option<(u32, u32)>) -> SpeculativeArchInput {
        let group = || {
            let decode_requests: Vec<SpeculativeDecodeInput> = (0..decodes)
                .map(|_| SpeculativeDecodeInput {
                    kv_len: kv,
                    query_len: 9,
                    committed_rows: 1,
                })
                .collect();
            let prefill_chunk_pairs: Vec<(u32, u32)> = prefill.into_iter().collect();
            let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|p| p.1).sum();
            SpeculativeArchGroupInput {
                batch_tokens: prefill_tokens + 9 * decodes,
                prefill_tokens,
                decode_tokens: 9 * decodes,
                prefill_chunk_pairs,
                decode_requests,
                total_kv_len: kv * decodes,
            }
        };
        SpeculativeArchInput {
            draft_tokens: 8,
            groups: (0..dp).map(|_| group()).collect(),
            tokens_per_source_rank: vec![],
        }
    }

    #[test]
    fn tp8_and_dp8_build_and_evaluate_every_slot() {
        for (tp, dp, path) in [
            (8u16, 1u16, MoePath::AgRs),
            (1, 8, MoePath::AgRs),
            (8, 1, MoePath::MegaMoe),
            (1, 8, MoePath::MegaMoe),
        ] {
            let model = build_model_with(tp, dp, path);
            assert_eq!(model.gpus_per_replica(), 8);
            assert_eq!(model.num_attn_dp_groups(), dp);
            assert_eq!(model.num_attn_shards(), tp);
            let mut slots = Vec::new();
            let mut scratch = Vec::new();
            let mut inputs = Vec::new();
            for input in [
                spec_input(dp as usize, 16, 32_768, None),
                spec_input(dp as usize, 4, 8192, Some((4096, 4096))),
            ] {
                model.check_input(&input).unwrap();
                model.eval_speculative_iter_with_inputs(&input, &mut slots, &mut scratch, &mut inputs);
                assert_eq!(inputs.len(), model.n_slots);
            }
        }
    }

    /// `indexer_split = rows`: the indexer's q quant and scoring see the last
    /// rank's slice (ceil(rows / 8) at full context, plus its decode requests),
    /// the key write keeps every row, and the block ids are all-gathered.
    #[test]
    fn tp8_rows_indexer_split_scores_a_slice_and_gathers_block_ids() {
        let input = spec_input(1, 4, 8192, Some((4096, 4096)));
        let slots_of = |split| {
            let model = build_with(MinimaxM4Parallel {
                indexer_split: split,
                moe_path: MoePath::MegaMoe,
                ..parallel(8, 1)
            });
            let manifest = model.cost_tree().manifest();
            let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
            model.eval_speculative_iter_with_inputs(&input, &mut slots, &mut scratch, &mut inputs);
            assert_eq!(inputs.len(), manifest.slots.len());
            manifest
                .slots
                .into_iter()
                .zip(inputs)
                .map(|(slot, inp)| (slot.name, serde_json::to_value(&inp).unwrap()))
                .collect::<Vec<_>>()
        };
        let input_of = |slots: &[(String, serde_json::Value)], suffix: &str| {
            slots
                .iter()
                .find(|(name, _)| name.ends_with(&format!("moe_layers.attn.{suffix}")))
                .map(|(_, v)| v.clone())
        };
        let replicated = slots_of(IndexerSplit::Replicated);
        let rows = slots_of(IndexerSplit::Rows);
        // Three attention sublayers (layer 0, dense, MoE) gain one gather each.
        assert_eq!(rows.len(), replicated.len() + 3);
        assert!(input_of(&replicated, "indexer_select_ag").is_none());

        let decode_rows = 4 * 9;
        assert_eq!(input_of(&replicated, "indexer.q_quant").unwrap()["num_tokens"], 4096 + decode_rows);
        // Rank 7: 512 prefill rows and the first (longest) of the 4 decode requests.
        assert_eq!(input_of(&rows, "indexer.q_quant").unwrap()["num_tokens"], 512 + 9);
        for split in [&replicated, &rows] {
            assert_eq!(input_of(split, "indexer.k_compress").unwrap()["num_tokens"], 4096);
        }
        // Structure-only kernels tie, so the packed chain carries the search.
        let logits = |split| input_of(split, "indexer.logits").unwrap();
        assert_eq!(logits(&replicated), serde_json::json!({"num_queries": 4096, "context_len": 8192}));
        assert_eq!(logits(&rows), serde_json::json!({"num_queries": 512, "context_len": 8192}));
        // Rank 7 is the busiest: 521 rows x 128 int32 ids per peer block.
        assert_eq!(
            input_of(&rows, "indexer_select_ag").unwrap()["bytes_per_peer"],
            (512 + 9) * 128 * 4
        );
    }

    #[test]
    fn tp8_has_sp_collectives_and_dp8_has_none() {
        let tp8 = build_model(8, 1).cost_tree().manifest();
        let dp8 = build_model(1, 8).cost_tree().manifest();
        let kinds = |m: &CostManifest| -> Vec<String> { m.slots.iter().map(|s| s.kind.clone()).collect() };
        let (k8, k1) = (kinds(&tp8), kinds(&dp8));
        assert!(k8.iter().any(|k| k == "row_all_gather"), "{k8:?}");
        // DP attention has no sequence-parallel gather; its only collectives
        // are the EP exchange's.
        assert!(!k1.iter().any(|k| k == "row_all_gather"));
        assert!(k1.iter().any(|k| k == "nvfp4_fused_moe"));
        let mega = build_model_with(1, 8, MoePath::MegaMoe).cost_tree().manifest();
        assert!(kinds(&mega).iter().any(|k| k == "mega_moe"));
    }

    #[test]
    fn mega_moe_grid_covers_the_expert_input_rank() {
        for ep in [16, 32, 64] {
            for (tp, owner) in [(8, true), (4, true), (8, false)] {
                let p = MinimaxM4Parallel {
                    attention_layout: if owner { AttentionLayout::RequestOwned } else { AttentionLayout::HeadParallel },
                    moe_path: MoePath::MegaMoe,
                    ..parallel(tp, ep / tp)
                };
                let expected = if owner { 8192 } else { 8192 / u32::from(tp) };
                let manifest = build_with(p).cost_tree().manifest();
                let expert = manifest.slots.iter().find(|slot| slot.kind == "mega_moe").unwrap();
                assert_eq!(expert.kernel_config["max_tokens_per_rank"], expected);
            }
        }
    }

    #[test]
    fn owner_attention_has_one_kv_owner_per_rank_and_evaluates_every_slot() {
        for g in [8u16, 4] {
            let model = build_owner(g);
            assert_eq!(model.gpus_per_replica(), 8);
            assert_eq!(model.num_attn_dp_groups(), 8);
            assert_eq!(model.num_attn_shards(), 1);
            let kv = model.kv_cache_layout();
            kv.check_placement(1).unwrap();
            assert_eq!(kv.parts[0].per_gpu_bytes_per_entry(), 68.0 * 256.0);
            let mut slots = Vec::new();
            let mut scratch = Vec::new();
            let mut inputs = Vec::new();
            let mut uneven = spec_input(8, 16, 32_768, None);
            uneven.groups[3] = spec_input(1, 4, 8192, Some((4096, 4096))).groups.remove(0);
            uneven.groups[5] = spec_input(1, 0, 8192, Some((0, 512))).groups.remove(0);
            for input in [spec_input(8, 16, 32_768, None), uneven] {
                model.check_input(&input).unwrap();
                model.eval_speculative_iter_with_inputs(&input, &mut slots, &mut scratch, &mut inputs);
                assert_eq!(inputs.len(), model.n_slots);
            }
            // the scheduler's groups are the owners, not the projection groups
            assert!(model.check_input(&spec_input(8 / g as usize, 4, 8192, None)).is_err());
        }
    }

    /// Slots are numbered in compile order and filled in eval order: every
    /// slot's logged input must be its own kernel's input type.
    #[test]
    fn every_slot_is_filled_with_its_own_kernels_input() {
        use crate::timing::SlotInput;
        for model in [build_owner(8), build_owner(4), build_model(8, 1), build_model(1, 8)] {
            let manifest = model.cost_tree().manifest();
            let dp = usize::from(model.num_attn_dp_groups());
            let mut input = spec_input(dp, 16, 32_768, None);
            input.groups[0] = spec_input(1, 4, 8192, Some((4096, 4096))).groups.remove(0);
            let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
            model.eval_speculative_iter_with_inputs(&input, &mut slots, &mut scratch, &mut inputs);
            for (slot, inp) in manifest.slots.iter().zip(&inputs) {
                let ok = match slot.kind.as_str() {
                    "single_gemm" => matches!(inp, SlotInput::Gemm(_)),
                    "residual_rms_norm" => matches!(inp, SlotInput::ResidualRmsNorm(_)),
                    "row_all_gather" | "moe_ep_reduce_scatter" => matches!(inp, SlotInput::MoeEpCollective(_)),
                    _ => true,
                };
                assert!(ok, "{} ({}) filled with another kernel's input", slot.name, slot.kind);
            }
        }
    }

    #[test]
    fn owner_attention_shards_projections_and_exchanges_q_and_o() {
        let manifest = build_owner(8).cost_tree().manifest();
        let slots: Vec<&str> = manifest.slots.iter().map(|s| s.name.as_str()).collect();
        for leaf in ["moe_layers.attn.q_to_owner", "moe_layers.attn.o_to_heads", "moe_layers.attn.owner_proj"] {
            assert!(slots.iter().any(|s| s.ends_with(leaf)), "{leaf} missing");
        }
        // the owner core is maxed over the 8 owners of the one projection group
        let attn_decode = slots.iter().filter(|s| s.ends_with("moe_layers.attn.attn_decode")).count();
        assert_eq!(attn_decode, 8);
    }

    #[test]
    fn rejects_a_draft_width_other_than_the_block() {
        let m = load_target();
        let d = load_draft();
        let mut p = parallel(8, 1);
        p.draft_tokens = 4;
        let routing = RoutingDistribution::uniform(m.n_routed_experts);
        let demand = ExpertDemand::popularity(&routing, m.num_moe_layers());
        assert!(build("x".into(), &m, &d, p, &demand, &PerfApiBridge::structure_only()).is_err());
    }
}
