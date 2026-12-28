//! MiniMax-M4 (the MSA v2 release, see `model/config/minimax_m4.README.md`)
//! verifying its DSpark block proposer, as a well-configured engine runs it
//! (best available kernels):
//!
//! - `minimax_m4_tp_attn_ep_moe_dspark`: TP attention + dense FFN with a
//!   sequence-parallel residual (all-gather before, reduce-scatter after each
//!   TP section) over `dp_size` attention groups, NVFP4 MegaMoE over
//!   EP = `tp_size x dp_size` on each rank's residual shard;
//! - `minimax_m4_dp_attn_ep_moe_dspark`: the same graph at `tp_size = 1`
//!   (each rank its own requests, all 128 heads), MegaMoE EP = `dp_size`;
//! - `minimax_m4_owner_attn_ep_moe_dspark`: request-owned attention (tech
//!   report §3.3.1): every rank owns its requests (KV, index cache, indexer,
//!   all-head MSA2), W_q / W_o and the dense FFN TP over projection groups of
//!   `tp_size`, `dp_size` groups, MegaMoE EP = `tp_size x dp_size` on each
//!   owner's own rows ([`AttentionPlacement::RequestOwned`]); with
//!   `attention_placement: dcp`, decode-only context-parallel attention over
//!   one projection group ([`AttentionPlacement::DecodeContextParallel`]);
//! - `minimax_m4_cp_prefill_ep_moe`: context-parallel prefill: one attention
//!   group of `tp_size x dp_size` ranks that split every chunk's rows, all
//!   holding the whole KV and index cache; W_q / W_o and the dense FFN TP over
//!   projection groups of `tp_size`; MegaMoE on each rank's own rows
//!   ([`AttentionPlacement::ContextParallel`]);
//! - `minimax_m4_pp` ([`pp`]): contiguous layer stages, each a DP-attention
//!   + EP-MegaMoE group of `dp_size` GPUs (prefill).
//!
//! With `draft_tokens = 0` the TP/DP archs are the target alone
//! ([`MinimaxM4TargetModel`], the chunked-prefill worker's face).
//!
//! ```text
//! prefix_broadcast [CP prefill] resident prefixes entering the ranks this step
//! tier_read_all_gather [TP prefill] prefixes read from the host tiers this step
//! prologue        embed_lookup (BF16, vocab-parallel), [tp>1] embed_rs
//! layer_0         MSA2 attention + dense FFN
//! dense_layers    MSA2 attention + SwiGLU MXFP8 dense FFN          (x3)
//! moe_layers      MSA2 attention + NVFP4 MegaMoE (gate, routed experts,
//!                 shared expert fused or separate per call)        (x64)
//! aux_gather      [tp>1, DSpark] row_all_gather of the 5 DSpark target layers
//! epilogue        final_norm, [tp>1] final_ag, lm_head, batch-sharded sampling
//! draft           DSpark: fc, 5 SWA layers (MXFP8 GEMMs per the draft's
//!                 quantization_config), lm_head, k Markov steps
//!                 (Ergo's draft stage, `ergo_vllm_mxfp4_tp_attn_ep_moe_dspark`)
//! ```
//!
//! Layer 0 is its own section (same kernels as the other dense layers) so the
//! first layer keeps its own locations in the cost tree.
//!
//! Each MSA2 attention sublayer's prologue is the one-launch pooled-index
//! write ([`AttentionPrologue::Fused`]); `Separate` (the q/k glue plus the
//! indexer's own key writes) serves a geometry the fused launch has no
//! measured rows for (the TP8 rank's 16 q heads).
//!
//! # SGLang HiSparse ([`MinimaxM4Model::with_hisparse`], `arch::hisparse`)
//!
//! The `hisparse_*` params of the TP/DP/owner tags move the MSA2 shared KV to host
//! DRAM:
//!
//! - **Host**: `msa2_kv`, the one 256-d FP8 E4M3 vector per token per layer
//!   (256 B per layer-token, 68 layers: 17,408 B per token per copy). Under TP
//!   each rank keeps its own copy (one KV head, replicated), so a TP group's
//!   host tier holds `tp` copies in `tp` GPUs' share of the node's DRAM.
//!   Under request-owned attention the owner alone keeps its requests' copy,
//!   in its own GPU's share.
//! - **GPU**: the NVFP4 4:1-compressed index keys (`msa2_index`: the indexer
//!   scores every block of the context every step), the DSpark draft's
//!   sliding-window pool (unchanged), and per request a fixed LRU device
//!   buffer of `buffer_tokens` KV slots per layer
//!   ([`crate::arch::hisparse::DEVICE_BUFFER_PART`], placed like `msa2_kv`,
//!   not prefix reusable).
//! - **Selection unit**: the indexer picks the top `sparse_topk_blocks` (128)
//!   blocks of `sparse_block_size` (16) tokens per layer per query row, the
//!   forced first block and last 9 visible blocks included: `top_k` = 2048
//!   tokens, from the config. A miss is a whole block; miss counts are in
//!   tokens (16 per missed block). The buffer is rounded up to whole blocks
//!   (the engine pages KV in 16-token blocks).
//! - **IO**: one H2D leaf per attention DP group, under a `Max` (DP tag: per
//!   rank; TP tag: per TP group, whose ranks each copy their own replica over
//!   their own link at once, so the group's per-GPU bytes are one copy's;
//!   owner tag: per rank, for the requests that rank owns):
//!   misses per layer summed over the group's decode requests at verify width
//!   `draft_tokens + 1`, times 256 B, times 68 layers; exposed is
//!   `exposed_io_fraction * bytes / h2d_gb_per_s`. M4 has no IndexShare: what
//!   could hide the copy is the lookahead-2 indexer (layer n's selection from
//!   layer n-2's residual); the fraction is unmeasured for M4.
//! - **Misses**: only from a replay-measured `hisparse_miss_table` at
//!   `top_k` 2048 and the rounded buffer. The analytic curve is three LRU
//!   points of token-granular GLM-5.1 DSA selections at width 1; M4 selects
//!   16-token blocks with a forced window and verifies 8 rows, and nothing
//!   measured states that curve for it, so it is not used. The GLM-5.3 B200
//!   kernel model (`hisparse_kernel_model`) is not an M4 param.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde_json::Value;

use crate::arch::contract::{
    split_short_appends, KvHostOffload, PrefixRedistribution, SpeculativeArchInput,
    SpeculativeUnifiedModel,
};
use crate::arch::ergo_vllm_mxfp4_tp_attn_ep_moe_dspark::{
    dense_weight_bytes, graph_padded, DraftStage, DraftStep, ErgoBackends, ErgoDsparkCfg,
    ErgoParallel,
};
use crate::arch::hisparse::{push_rank_step, HisparseConfig, HisparseRankStep};
use crate::arch::kv_layout::{
    gqa_placement, ElementType, EngineOverhead, KvCacheLayout, KvCachePart, KvGrowth, KvPrecision,
    ModelRole, PartStorage,
};
use crate::arch::minimax_m4_weights::{dspark_draft_weights, MinimaxM4WeightPlacement};
use crate::arch::weight_layout::WeightLayout;
use crate::common::Fabric;
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::moe_ep_all_gather::MoeEpCollectiveKernelInput;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, FixedCollectiveKernel,
    FixedCollectiveKernelInput, FixedCollectiveOp, MoeEpReduceScatterKernel,
    MoeEpReduceScatterKernelConfig, ResidualRmsNormKernel, ResidualRmsNormKernelConfig,
    ResidualRmsNormKernelInput, RowAllGatherKernel, RowAllGatherKernelConfig, SingleGemmKernel,
    SingleGemmKernelConfig, SingleGemmKernelInput,
};
use crate::timing::result::Probe;
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, SlotInput,
};
use crate::worklet::minimax_m4_attn_cp_tp::{
    CpRankInput, MinimaxM4AttnCpTpWorklet, MinimaxM4AttnCpTpWorkletConfig,
    MinimaxM4AttnCpTpWorkletInput,
};
pub use crate::worklet::minimax_m4_attn_dcp_tp::DcpExchange;
use crate::worklet::minimax_m4_attn_dcp_tp::{
    MinimaxM4AttnDcpTpWorklet, MinimaxM4AttnDcpTpWorkletConfig, MinimaxM4AttnDcpTpWorkletInput,
};
use crate::worklet::minimax_m4_attn_owner_tp::{
    MinimaxM4AttnOwnerTpWorklet, MinimaxM4AttnOwnerTpWorkletInput, OwnerAttnInput,
};
use crate::worklet::minimax_m4_attn_tp::{
    index_key_bytes, nccl_collective, IndexerSplit, MinimaxM4AttnTpWorklet,
    MinimaxM4AttnTpWorkletConfig, MinimaxM4AttnTpWorkletInput,
};
use crate::worklet::minimax_m4_dense_mlp_tp::{
    MinimaxM4DenseMlpTpWorklet, MinimaxM4DenseMlpTpWorkletConfig, MinimaxM4DenseMlpTpWorkletInput,
};
use crate::worklet::minimax_m4_mega_moe_ep::{
    MinimaxM4MegaMoeEpWorklet, MinimaxM4MegaMoeEpWorkletConfig, MinimaxM4MegaMoeEpWorkletInput,
};

pub mod pp;
mod target;
pub use target::MinimaxM4TargetModel;

const ARCH_KIND: &str = "minimax_m4_ep_moe_dspark";

/// KV page in tokens: one MSA2 selection block (report §3.1, "KV block size").
pub const KV_BLOCK_TOKENS: u32 = 16;

/// The layout part of the MSA2 shared KV vector, the part HiSparse offloads.
pub const MSA2_KV_PART: &str = "msa2_kv";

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

fn quantization(root: &Value, key: &str) -> Result<String> {
    root.get("quantization_config")
        .and_then(|q| q.get(key))
        .and_then(Value::as_str)
        .map(str::to_string)
        .with_context(|| format!("missing string field `quantization_config.{key}`"))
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

/// The released precision (`quantization_config`), the only one priced:
/// every projection (attention + index Q/K, dense FFN, shared expert) MXFP8,
/// routed experts NVFP4 (W4A4 MegaMoE), index cache NVFP4.
const PROJECTION_DTYPE: DType = DType::Mxfp8E4m3;

/// Bytes of one NVFP4 expert with `params` weights: E2M1 values, one E4M3
/// scale per 16, and its two FP32 global scales.
fn nvfp4_expert_bytes(params: u64) -> u64 {
    params * 9 / 16 + 2 * 4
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
        for key in [
            "attention_projections",
            "indexer_projections",
            "dense_ffn",
            "shared_expert",
        ] {
            let format = quantization(&root, key)?;
            ensure!(
                format == "mxfp8",
                "quantization_config.{key}: the arch prices MXFP8 projections, got {format:?}"
            );
        }
        for key in ["routed_experts", "index_cache"] {
            let format = quantization(&root, key)?;
            ensure!(
                format == "nvfp4",
                "quantization_config.{key}: the arch prices NVFP4, got {format:?}"
            );
        }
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
            cfg.first_k_dense_replace >= 1 && cfg.first_k_dense_replace < cfg.num_hidden_layers,
            "first_k_dense_replace {} must leave a dense first layer and MoE layers",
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
    /// expert EP `ep` with `num_redundant_experts` extra (EPLB) slots over the
    /// group: BF16 embedding and LM head (vocab-parallel over TP), MXFP8
    /// attention, indexer, dense FFN and shared expert ([`dense_weight_bytes`]:
    /// per-32 scales included), NVFP4 routed experts on each rank's
    /// `(E + R) / ep` slots, BF16 router (over the logical experts).
    pub fn per_gpu_weight_bytes(&self, tp: u32, ep: u32, num_redundant_experts: u32) -> u64 {
        let h = u64::from(self.hidden_size);
        let tp64 = u64::from(tp);
        let embed_head = 2 * (u64::from(self.vocab_size) / tp64) * h * 2;
        let heads = u64::from(self.num_attention_heads) / tp64;
        let attn = u64::from(self.num_hidden_layers)
            * dense_weight_bytes(
                PROJECTION_DTYPE,
                (heads * u64::from(self.head_dim)
                    + u64::from(self.head_dim)
                    + heads * u64::from(self.v_head_dim)
                    + (u64::from(self.index_n_heads) + 1) * u64::from(self.index_head_dim))
                    * h,
            );
        let dense = u64::from(self.num_dense_layers())
            * dense_weight_bytes(
                PROJECTION_DTYPE,
                3 * (u64::from(self.intermediate_size) / tp64) * h,
            );
        let local_experts = u64::from((self.n_routed_experts + num_redundant_experts) / ep);
        let moe = u64::from(self.num_moe_layers())
            * (local_experts * nvfp4_expert_bytes(self.expert_params())
                + dense_weight_bytes(
                    PROJECTION_DTYPE,
                    u64::from(self.n_shared_experts) * self.expert_params(),
                )
                + u64::from(self.n_routed_experts) * h * 2);
        embed_head + attn + dense + moe
    }
}

// ---------------------------------------------------------------------------
// Backends & Parallelism

#[derive(Clone, Debug)]
pub struct MinimaxM4Backends {
    /// MXFP8 projection GEMMs (the activation quantization is taken as fused
    /// into its producer).
    pub mxfp8_gemm: Vec<&'static str>,
    pub bf16_gemm: Vec<&'static str>,
    pub elementwise: Vec<&'static str>,
    pub norm: Vec<&'static str>,
    /// The attention sublayer's residual add + RMSNorm (`residual_rms_norm`:
    /// post_norm, and in_norm where its output stays BF16); best per shape.
    pub attn_residual_norm: Vec<&'static str>,
    /// The attention input norm with the residual add and the MXFP8 cast of
    /// the projection operand fused (`rms_norm_mxfp8`, residual), used where
    /// the norm feeds the rank's own MXFP8 projection (tp 1).
    pub attn_in_norm_mxfp8: Vec<&'static str>,
    /// The MoE layers' post-attention norm as one `rms_norm_mxfp8` launch
    /// that also writes the routed NVFP4 operand (`nvfp4_out`).
    pub post_norm_nvfp4: Vec<&'static str>,
    pub act: Vec<&'static str>,
    pub sp_collective: Vec<&'static str>,
    pub mega_gate: Vec<&'static str>,
    /// NVFP4 W4A4 MegaMoE without the shared expert: SGLang's sgl-deep-gemm
    /// `nvfp4_mega_moe`.
    pub mega_moe_nvfp4: Vec<&'static str>,
    /// The NVFP4 MegaMoE launch with the MXFP8 shared expert fused.
    pub mega_moe_nvfp4_fused_shared: Vec<&'static str>,
    /// Candidate MSA2 decode / verify and prefill kernels, selected per shape.
    pub sparse_attn_decode: Vec<&'static str>,
    pub sparse_attn_prefill: Vec<&'static str>,
    /// MSA2 QK glue (`qk_norm_rope_fp8_kv_write`, shared-vector form) of the
    /// separate prologue.
    pub qk_glue: Vec<&'static str>,
    /// The one-launch prologue (`qk_norm_rope_fp8_kv_write_pooled_index`).
    pub attn_prologue: Vec<&'static str>,
    /// The indexer's own key path (separate prologue only).
    pub indexer_kv: Vec<&'static str>,
    pub indexer_elementwise: Vec<&'static str>,
    /// Decode context parallelism's global top-k merge of the ranks'
    /// candidate blocks.
    pub candidate_topk: Vec<&'static str>,
    pub fused_ag_gemm: Vec<&'static str>,
    pub cute_gemm_rs: Vec<&'static str>,
}

impl Default for MinimaxM4Backends {
    fn default() -> Self {
        Self {
            mxfp8_gemm: vec!["deepgemm_mxfp8"],
            bf16_gemm: vec!["torch_linear_vllm"],
            elementwise: vec!["triton_vllm"],
            norm: vec!["vllm_cuda"],
            attn_residual_norm: vec!["vllm_cuda", "vllm_inductor", "flashinfer"],
            attn_in_norm_mxfp8: vec!["tilelang"],
            post_norm_nvfp4: vec!["tilelang"],
            act: vec!["vllm_cuda"],
            sp_collective: vec!["mnnvl_lamport"],
            mega_gate: vec!["deepgemm_sm100"],
            mega_moe_nvfp4: vec!["sgl_deepgemm_nvfp4"],
            mega_moe_nvfp4_fused_shared: vec!["deepgemm_sm100_upstream_nvfp4_gs"],
            sparse_attn_decode: vec![
                "cute_paged_decode",
                "gluon_paged_tcgen05",
                "msa2_official_q8kv8",
                "split_decode",
                "tilelang",
                "triton",
            ],
            sparse_attn_prefill: vec![
                "fa4_paged_prefill",
                "msa2_official_q8kv8",
                "sm100_paged_umma",
                "tilelang",
                "triton",
            ],
            qk_glue: vec!["triton_shared_kv"],
            attn_prologue: vec!["cuda_one_launch"],
            indexer_kv: vec!["tilelang"],
            indexer_elementwise: vec!["triton"],
            candidate_topk: vec!["deep_select"],
            fused_ag_gemm: vec!["vllm_symm_mem"],
            cute_gemm_rs: vec!["vllm_cutedsl"],
        }
    }
}

/// What runs between the qkv/index projection and the indexer's selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionPrologue {
    /// One launch writes the FP8 q / KV and the pooled NVFP4 index keys.
    Fused,
    /// The q/k glue alone; the indexer compresses and stores its own keys.
    Separate,
}

impl AttentionPrologue {
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "fused" => Ok(Self::Fused),
            "separate" => Ok(Self::Separate),
            other => anyhow::bail!("attention_prologue must be fused or separate, got {other:?}"),
        }
    }
}

/// Where a request's attention state lives and which ranks run its attention.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionPlacement {
    /// A DP group shards its attention heads over `tp_size` ranks (TP / DP
    /// archs); the KV and index cache are replicated on them.
    HeadParallel,
    /// Every rank owns its requests' KV, index cache, indexer and all-head
    /// attention; only W_q / W_o (and the dense FFN) are TP over the
    /// projection group (`MinimaxM4AttnOwnerTpWorklet`).
    RequestOwned,
    /// Decode only, one projection group: every request's KV and index keys
    /// sharded by selection block over the `tp` ranks, which score, select
    /// and attend their own blocks and exchange candidates and partial
    /// outputs (`MinimaxM4AttnDcpTpWorklet`).
    DecodeContextParallel { exchange: DcpExchange },
    /// Prefill only, one attention group over every rank: each chunk's rows
    /// split into contiguous segments, one per rank, and the KV and index
    /// cache replicated on all of them (`MinimaxM4AttnCpTpWorklet`).
    ContextParallel,
}

impl AttentionPlacement {
    /// The owner tag's `attention_placement`, with the DCP exchange keys
    /// (`dcp_exchange`, `dcp_exchange_sync_us`; checked for `dcp` only).
    pub fn parse(s: &str, dcp_exchange: &str, dcp_exchange_sync_us: f64) -> Result<Self> {
        match s {
            "owner" => Ok(Self::RequestOwned),
            "dcp" => Ok(Self::DecodeContextParallel {
                exchange: DcpExchange::parse(dcp_exchange, dcp_exchange_sync_us)?,
            }),
            other => anyhow::bail!("attention_placement must be owner or dcp, got {other:?}"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MinimaxM4Parallel {
    pub tp_size: u16,
    pub dp_size: u16,
    pub gpu_name: String,
    pub max_model_len: u32,
    pub max_batch_tokens: u32,
    pub cudagraph_capture_sizes: Vec<u32>,
    /// 0 = target-only decoding; 1..=block_size = DSpark verifying k tokens.
    pub draft_tokens: u32,
    /// Padded rows from which TP sections compare the fused BF16 all-gather +
    /// GEMM / GEMM + reduce-scatter with the MXFP8 GEMM paths.
    pub fused_ag_min_rows: u32,
    pub fused_rs_min_rows: u32,
    pub attention_prologue: AttentionPrologue,
    /// Placement of the block indexer on the TP attention ranks (head-parallel
    /// attention only).
    pub indexer_split: IndexerSplit,
    pub attention: AttentionPlacement,
    /// Every DSpark draft TP all-reduce as an NCCL all-reduce (no fused
    /// all-reduce + norm launch), as the owner deployment's draft runs on a
    /// projection group the fused kernel was not set up for.
    pub draft_nccl_all_reduce: bool,
    /// Where the routed experts sit on the EP group's slots: contiguous (no
    /// redundancy), EPLB over `num_redundant` extra slots, or forced balance.
    pub expert_placement: SlotPlacement,
    pub backends: MinimaxM4Backends,
}

/// The EP group's slot placement from the arch keys `num_redundant_experts`
/// and `force_load_balance` (named as DeepSeek-V4.1's DeepInfer keys): forced
/// balance over all slots when set, else EPLB when there are redundant slots,
/// else the contiguous one-slot-per-expert layout.
pub fn expert_placement(num_redundant_experts: u32, force_load_balance: bool) -> SlotPlacement {
    if force_load_balance {
        SlotPlacement::ForcedBalance {
            num_redundant: num_redundant_experts,
        }
    } else if num_redundant_experts > 0 {
        SlotPlacement::Eplb {
            num_redundant: num_redundant_experts,
        }
    } else {
        SlotPlacement::Contiguous
    }
}

impl MinimaxM4Parallel {
    pub fn ep_size(&self) -> u16 {
        self.tp_size * self.dp_size
    }

    /// Attention DP groups the scheduler fills: one per rank under owner
    /// attention, one over all ranks under context parallelism, else one per
    /// TP group.
    pub fn attn_dp_groups(&self) -> u16 {
        match self.attention {
            AttentionPlacement::HeadParallel | AttentionPlacement::DecodeContextParallel { .. } => {
                self.dp_size
            }
            AttentionPlacement::RequestOwned => self.ep_size(),
            AttentionPlacement::ContextParallel => 1,
        }
    }

    /// Ranks one request's attention state is placed on.
    pub fn attn_shards(&self) -> u16 {
        match self.attention {
            AttentionPlacement::HeadParallel | AttentionPlacement::DecodeContextParallel { .. } => {
                self.tp_size
            }
            AttentionPlacement::RequestOwned => 1,
            AttentionPlacement::ContextParallel => self.ep_size(),
        }
    }

    /// How a prefix stored once between the ranks reaches the ranks that
    /// replicate it. MSA2's one KV head and its index keys are whole on every
    /// TP rank, so a target-only (prefill) TP group gathers its tier reads.
    /// The speculative face lists none: its ranks each keep, and read, a
    /// whole copy.
    pub fn prefix_redistribution(&self) -> PrefixRedistribution {
        match self.attention {
            AttentionPlacement::ContextParallel => PrefixRedistribution::WholePrefix,
            AttentionPlacement::HeadParallel if self.tp_size > 1 && self.draft_tokens == 0 => {
                PrefixRedistribution::TierReads
            }
            AttentionPlacement::HeadParallel
            | AttentionPlacement::DecodeContextParallel { .. }
            | AttentionPlacement::RequestOwned => PrefixRedistribution::None,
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
    /// GPU, step rows, draft tokens and the draft kernels).
    fn draft_parallel(&self) -> ErgoParallel {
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
            backends: ErgoBackends {
                bf16_gemm: self.backends.bf16_gemm.clone(),
                mxfp8_gemm: self.backends.mxfp8_gemm.clone(),
                elementwise: self.backends.elementwise.clone(),
                rms_norm: self.backends.norm.clone(),
                act: self.backends.act.clone(),
                draft_ar_fusion: if self.draft_nccl_all_reduce {
                    Vec::new()
                } else {
                    ErgoBackends::default().draft_ar_fusion
                },
                ..ErgoBackends::default()
            },
        }
    }
}

/// The largest share a tier read's all-gather moves at once: the top of the
/// all-gather's measured sizes ([`FixedCollectiveKernel`]'s grid).
const MAX_ALL_GATHER_BYTES: u64 = 1 << 28;

// ---------------------------------------------------------------------------
// KV cache layout

/// Every part the model holds, per one copy, placed on the `tp` attention
/// shards of a DP group (`tp` = 1 under owner attention: the owner holds it
/// all; the DSpark draft, which runs TP over the projection group, is then
/// counted whole on the owner, the group mean):
/// - `msa2_kv`: one 256-d FP8 E4M3 vector per token per layer (K = it, V =
///   its nope slice; no block scale), replicated on every TP rank (one KV head);
/// - `msa2_index`: one compressed index key per 4 tokens per layer, 128 NVFP4
///   values + E4M3 scales per 16 (72 B, the released `idx_cache` layout), replicated;
/// - not listed: the 4:1 key compressor's pending state (the released
///   engine keeps a BF16 ring of the latest 32 raw index keys per layer,
///   68 x 8 KiB = 544 KiB per request), which a prefix hit recomputes from
///   the last <= 3 tokens; listing it as a window would make vLLM-style
///   accounting charge its in-flight tokens (~0.5 GiB per request);
/// - `dspark_draft`: the draft's BF16 sliding-window layers, KV heads placed
///   as vLLM (split by TP, one replicated head per rank when TP exceeds
///   them), its own pool (a well-configured engine sizes it to the window).
pub fn kv_cache_layout(
    model: &MinimaxM4ModelCfg,
    draft: &ErgoDsparkCfg,
    tp_size: u16,
) -> KvCacheLayout {
    kv_cache_layout_placed(model, draft, tp_size, false)
}

/// [`kv_cache_layout`], with the target's KV and index keys sharded over the
/// `tp` shards instead of replicated when `context_sharded` (decode context
/// parallelism: each rank holds `1/tp` of every request's blocks).
pub fn kv_cache_layout_placed(
    model: &MinimaxM4ModelCfg,
    draft: &ErgoDsparkCfg,
    tp_size: u16,
    context_sharded: bool,
) -> KvCacheLayout {
    let tp = u32::from(tp_size);
    let target = |part: KvCachePart| {
        if context_sharded {
            part.sharded(tp)
        } else {
            part.replicated(tp)
        }
    };
    let layers = u64::from(model.num_hidden_layers);
    let kv_bpt = layers * u64::from(model.head_dim); // FP8: 1 B/elem
    let index_entry = layers * u64::from(index_key_bytes(model.index_head_dim));
    let draft_bpt = u64::from(draft.num_hidden_layers)
        * 2
        * u64::from(draft.num_key_value_heads)
        * u64::from(draft.head_dim)
        * 2;
    KvCacheLayout::new()
        .with_part(target(KvCachePart::per_token(
            "msa2_kv",
            kv_bpt,
            KvPrecision::FP8_E4M3,
        )))
        .with_part(target(KvCachePart::compressed(
            "msa2_index",
            model.index_compress_ratio,
            index_entry,
            KvPrecision::block_scaled(ElementType::Fp4E2m1, ElementType::Fp8E4m3, 16),
        )))
        .with_part(
            KvCachePart::sliding_window(
                "dspark_draft",
                draft.sliding_window,
                draft_bpt,
                KvPrecision::BF16,
            )
            .held_by(ModelRole::Draft)
            .stored_in(PartStorage::OwnPool)
            .placed(gqa_placement(
                u64::from(draft.num_key_value_heads),
                u64::from(tp),
            )),
        )
        .with_engine(EngineOverhead {
            block_tokens: Some(KV_BLOCK_TOKENS),
            fixed_device_bytes: 0,
        })
}

/// `layout` as a PD decode takes a context into it: the draft's sliding window
/// is one full window of state per request, as GLM-5.3-Flash's `dflash2_draft`
/// is declared, which no prefill sends and the decode builds itself. The
/// decode's own accounting keeps [`kv_cache_layout`].
///
/// Building it is not priced: neither moving the window (2,048 tokens x
/// 5,120 B, about 10.5 MB a request) nor computing it on the decode, which
/// runs the draft context commit on up to 2,048 rows and needs the DSpark
/// target layers' features of those rows, which the prefill does not send
/// either.
fn draft_window_state(mut layout: KvCacheLayout) -> KvCacheLayout {
    for part in &mut layout.parts {
        if let (ModelRole::Draft, KvGrowth::SlidingWindow { window_tokens }) =
            (part.model, part.growth)
        {
            part.growth = KvGrowth::PerRequest;
            part.bytes_per_entry *= u64::from(window_tokens);
        }
    }
    layout
}

// ---------------------------------------------------------------------------
// Helpers

/// The scoring function the mega gate kernel runs for the model's own:
/// DeepGEMM's BF16 mega gate supports only `sqrtsoftplus`, which stands for
/// M4's `sigmoid` (same GEMM, top-k and slot map; only the per-logit scoring
/// op differs). Proxy.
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
    Ok(Op::new(
        name.clone(),
        std::sync::Arc::new(build(name, cfg, bridge)?),
    ))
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
    ev.push(metrics, || input.into());
}

fn ew(b: &MinimaxM4Backends, gpu: &str, input: u32, output: u32) -> ElementwiseKernelConfig {
    ElementwiseKernelConfig {
        backends: b.elementwise.clone(),
        gpu_name: gpu.to_string(),
        input_bytes_per_token: input.into(),
        output_bytes_per_token: output.into(),
    }
}

fn row_all_gather(
    b: &MinimaxM4Backends,
    gpu: &str,
    tp: u32,
    h: u32,
    max_total: u32,
    extra_totals: &[u32],
) -> RowAllGatherKernelConfig {
    RowAllGatherKernelConfig {
        backends: b.sp_collective.clone(),
        gpu_name: gpu.to_string(),
        num_gpus: tp,
        hidden_size: h.into(),
        dtype: DType::Bf16,
        fabric: Fabric::Nvlink.as_str().to_string(),
        max_total_tokens: max_total,
        extra_total_tokens: extra_totals.to_vec(),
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
    index_compress_ratio: u32,
    /// Prefixes the ranks hold once between them, copied to every rank: a
    /// context-parallel prefill's resident prefixes (broadcast), or what a
    /// head-parallel TP prefill read from the host tiers (all-gather).
    prefix_redistribute: Option<Op<FixedCollectiveKernel>>,
    embed_lookup: Op<ElementwiseKernel>,
    embed_rs: Option<Op<MoeEpReduceScatterKernel>>,
    layer0_attn: AttnSublayer,
    dense_attn: AttnSublayer,
    dense_mlp: MinimaxM4DenseMlpTpWorklet,
    moe_attn: AttnSublayer,
    moe: MinimaxM4MegaMoeEpWorklet,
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
    weights: WeightLayout,
    /// SGLang HiSparse (see [`MinimaxM4Model::with_hisparse`]); `None` keeps
    /// the cache on the GPU.
    hisparse: Option<M4Hisparse>,
}

/// HiSparse as one M4 model serves it.
#[derive(Clone, Debug)]
struct M4Hisparse {
    config: HisparseConfig,
    /// The offloaded KV one GPU copies per layer-token (one copy, 256 B).
    kv_bytes_per_layer_token: u64,
    layers: u32,
    offload: KvHostOffload,
    /// `msa2_kv` as the GPU layout had it, for the PD hand-off receiver.
    offloaded_part: KvCachePart,
}

/// The attention sublayer of a layer, by [`AttentionPlacement`].
enum AttnSublayer {
    Tp(MinimaxM4AttnTpWorklet),
    Owner(MinimaxM4AttnOwnerTpWorklet),
    Dcp(MinimaxM4AttnDcpTpWorklet),
    /// One worklet over all projection groups (the KV gather joins them).
    Cp(MinimaxM4AttnCpTpWorklet),
}

impl AttnSublayer {
    fn build(
        name: String,
        cfg: &MinimaxM4AttnTpWorkletConfig,
        parallel: &MinimaxM4Parallel,
        bridge: &PerfApiBridge,
    ) -> std::result::Result<Self, BuildError> {
        Ok(match parallel.attention {
            AttentionPlacement::HeadParallel => Self::Tp(MinimaxM4AttnTpWorklet::build(
                name,
                MinimaxM4AttnTpWorklet::resolve_config(cfg),
                bridge,
            )?),
            AttentionPlacement::RequestOwned => Self::Owner(MinimaxM4AttnOwnerTpWorklet::build(
                name,
                MinimaxM4AttnOwnerTpWorklet::resolve_config(cfg),
                bridge,
            )?),
            AttentionPlacement::DecodeContextParallel { exchange } => {
                Self::Dcp(MinimaxM4AttnDcpTpWorklet::build(
                    name,
                    MinimaxM4AttnDcpTpWorklet::resolve_config(&MinimaxM4AttnDcpTpWorkletConfig {
                        attn: cfg.clone(),
                        exchange,
                        candidate_topk_backends: parallel.backends.candidate_topk.clone(),
                    }),
                    bridge,
                )?)
            }
            AttentionPlacement::ContextParallel => Self::Cp(MinimaxM4AttnCpTpWorklet::build(
                name,
                MinimaxM4AttnCpTpWorklet::resolve_config(&MinimaxM4AttnCpTpWorkletConfig {
                    attn: cfg.clone(),
                    ranks: u32::from(parallel.ep_size()),
                }),
                bridge,
            )?),
        })
    }

    /// The sublayer on every rank: one copy per DP / projection group, maxed.
    fn compile(&self, groups: u16, b: &mut CostTreeBuilder) -> CostNode {
        match self {
            Self::Tp(w) => group_max(groups, b, |b| w.compile(b)),
            Self::Owner(w) => group_max(groups, b, |b| w.compile(b)),
            Self::Dcp(w) => group_max(groups, b, |b| w.compile(b)),
            Self::Cp(w) => w.compile(b),
        }
    }

    fn eval(&self, step: &MultiStep, ev: &mut Evaluator) {
        if let Self::Cp(w) = self {
            return w.eval(&step.context_parallel, ev);
        }
        for g in &step.groups {
            self.eval_group(g, ev);
        }
    }

    fn eval_group(&self, g: &GroupStep, ev: &mut Evaluator) {
        match self {
            Self::Cp(_) => unreachable!("context parallelism evaluates all ranks at once"),
            Self::Tp(w) => w.eval(&g.attn_input(), ev),
            Self::Owner(w) => w.eval(
                &MinimaxM4AttnOwnerTpWorkletInput {
                    owners: g.owners.clone(),
                },
                ev,
            ),
            Self::Dcp(w) => w.eval(
                &MinimaxM4AttnDcpTpWorkletInput {
                    rows: g.num_tokens,
                    per_rank_rows: g.per_rank_rows.clone(),
                    decode_kv_lens: g.decode_kv_lens.clone(),
                },
                ev,
            ),
        }
    }
}

#[derive(Clone, Debug)]
struct GroupStep {
    /// The group's padded rows.
    num_tokens: u32,
    /// The busiest rank's residual rows: `cdiv(num_tokens, tp)`, or the
    /// largest owner's rows under owner attention.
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

impl GroupStep {
    fn attn_input(&self) -> MinimaxM4AttnTpWorkletInput {
        MinimaxM4AttnTpWorkletInput {
            num_tokens: self.num_tokens,
            shard_tokens: self.shard_tokens,
            decode_kv_lens: self.decode_kv_lens.clone(),
            prefill_chunks: self.prefill_chunks.clone(),
        }
    }
}

#[derive(Clone, Debug)]
struct MultiStep {
    groups: Vec<GroupStep>,
    /// Rows each EP rank enters the MoE layers with (group-major, `tp` ranks
    /// per group: each the group's residual shard, or the owner's own rows).
    ep_rank_tokens: Vec<u32>,
    /// One HiSparse miss copy per attention DP group, i.e. per input group
    /// (empty without HiSparse).
    hisparse: Vec<HisparseRankStep>,
    /// Under context parallelism: each rank's query segments (empty otherwise).
    context_parallel: MinimaxM4AttnCpTpWorkletInput,
    /// Resident prefixes (tokens) broadcast to the context-parallel ranks.
    redistributed_prefixes: Vec<u32>,
}

/// One copy per group running at once, maxed.
fn group_max(
    groups: u16,
    b: &mut CostTreeBuilder,
    mut f: impl FnMut(&mut CostTreeBuilder) -> CostNode,
) -> CostNode {
    if groups == 1 {
        return f(b);
    }
    CostNode::Max {
        overlap: 1.0,
        children: (0..groups).map(|_| f(b)).collect(),
    }
}

/// One projection group's step from its owners' own steps: the group
/// gathers every owner's rows (collectives split by owner), runs the
/// group-wide leaves (projections, LM head, draft) on their union, and keeps
/// each owner's attention inputs for the owner core.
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
        decode_kv_lens: owners
            .iter()
            .flat_map(|o| o.decode_kv_lens.iter().copied())
            .collect(),
        prefill_chunks: owners
            .iter()
            .flat_map(|o| o.prefill_chunks.iter().copied())
            .collect(),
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
        return Err(fit_failed(format!(
            "tp_size ({tp}) and dp_size ({dp}) must be >= 1"
        )));
    }
    let ep = tp * dp;
    if parallel.attention == AttentionPlacement::RequestOwned && tp < 2 {
        return Err(fit_failed(format!(
            "owner attention shards W_q / W_o over a projection group of >= 2 ranks, got tp {tp}"
        )));
    }
    if matches!(
        parallel.attention,
        AttentionPlacement::DecodeContextParallel { .. }
    ) {
        if dp != 1 || tp < 2 {
            return Err(fit_failed(format!(
                "decode context parallelism shards attention over one group of >= 2 ranks, \
                 got tp {tp} x dp {dp}"
            )));
        }
        // Each rank stores only its own blocks of the index cache: the fused
        // prologue (every rank writing every new key) is not this layout.
        if parallel.attention_prologue == AttentionPrologue::Fused {
            return Err(fit_failed(
                "attention_prologue = fused is not available with attention_placement = dcp"
                    .to_string(),
            ));
        }
    }
    let context_parallel = parallel.attention == AttentionPlacement::ContextParallel;
    if context_parallel && (ep < 2 || parallel.draft_tokens != 0) {
        return Err(fit_failed(format!(
            "context-parallel prefill splits rows over >= 2 ranks and runs the target alone, \
             got {ep} rank(s) and {} draft tokens",
            parallel.draft_tokens
        )));
    }
    if parallel.indexer_split != IndexerSplit::Replicated
        && parallel.attention != AttentionPlacement::HeadParallel
    {
        return Err(fit_failed(
            "indexer_split applies to head-parallel attention; owner attention runs the \
             indexer on each rank's own requests"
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
    let slots = parallel
        .expert_placement
        .num_slots(model.n_routed_experts as usize) as u32;
    if slots % ep != 0 {
        return Err(fit_failed(format!(
            "{slots} physical expert slots ({} experts + {} redundant) must split over {ep} EP ranks",
            model.n_routed_experts,
            slots - model.n_routed_experts
        )));
    }
    if demand.num_experts() != model.n_routed_experts as usize {
        return Err(fit_failed(format!(
            "expert demand covers {} experts, expected {}",
            demand.num_experts(),
            model.n_routed_experts
        )));
    }

    let has_tp = tp > 1;
    let g = parallel.gpu_name.clone();
    let g = g.as_str();
    let b = parallel.backends.clone();
    let h = model.hidden_size;
    // The rows of one TP / projection group: a DP group's own budget, its
    // ranks' part of the one batch context parallelism splits over all ranks,
    // or under owner attention every owner's own budget together.
    let group_budget = match parallel.attention {
        AttentionPlacement::ContextParallel => parallel.max_step_rows().div_ceil(dp),
        AttentionPlacement::RequestOwned => parallel.max_step_rows() * tp,
        AttentionPlacement::HeadParallel | AttentionPlacement::DecodeContextParallel { .. } => {
            parallel.max_step_rows()
        }
    };
    let max_total = group_budget.div_ceil(tp) * tp;
    // A full context-parallel chunk exchanges a balanced group total, which
    // can fall between the collectives' standard sweep points.
    let extra_totals: Vec<u32> = context_parallel.then_some(max_total).into_iter().collect();
    let decode_q_len = parallel.draft_tokens + 1;

    // Prologue: BF16 vocab-parallel embedding, then its partial sums
    // reduce-scattered onto the residual shards.
    let pro = format!("{name}.prologue");
    let embed_lookup = atomic(
        &pro,
        "embed_lookup",
        ew(&b, g, 8 + 2 * h, 2 * h),
        ElementwiseKernel::build,
        bridge,
    )?;
    let embed_rs = has_tp
        .then(|| {
            atomic(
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
                    extra_total_tokens: extra_totals.clone(),
                },
                MoeEpReduceScatterKernel::build,
                bridge,
            )
        })
        .transpose()?;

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
        max_model_len: parallel.max_model_len,
        select_block: model.sparse_block_size,
        select_top_k: model.sparse_topk_blocks,
        decode_q_len,
        max_total_tokens: max_total,
        fused_ag_min_rows: parallel.fused_ag_min_rows,
        fused_rs_min_rows: parallel.fused_rs_min_rows,
        gemm_backends: b.mxfp8_gemm.clone(),
        gemm_dtype: PROJECTION_DTYPE,
        fused_ag_backends: b.fused_ag_gemm.clone(),
        fused_rs_backends: b.cute_gemm_rs.clone(),
        norm_backends: b.attn_residual_norm.clone(),
        norm_mxfp8_backends: b.attn_in_norm_mxfp8.clone(),
        post_norm_in_moe: false,
        sp_collective_backends: b.sp_collective.clone(),
        fused_prologue_backends: (parallel.attention_prologue == AttentionPrologue::Fused)
            .then(|| b.attn_prologue.clone()),
        glue_backends: b.qk_glue.clone(),
        indexer_kv_backends: b.indexer_kv.clone(),
        indexer_elementwise_backends: b.indexer_elementwise.clone(),
        attn_decode_backends: b.sparse_attn_decode.clone(),
        attn_prefill_backends: b.sparse_attn_prefill.clone(),
        indexer_split: parallel.indexer_split,
    };
    let attn = |section: &str, cfg: &MinimaxM4AttnTpWorkletConfig| {
        AttnSublayer::build(format!("{name}.{section}.attn"), cfg, &parallel, bridge)
    };
    let layer0_attn = attn("layer_0", &attn_cfg)?;
    let dense_attn = attn("dense_layers", &attn_cfg)?;
    let dense_mlp = MinimaxM4DenseMlpTpWorklet::build(
        format!("{name}.dense_layers.mlp"),
        MinimaxM4DenseMlpTpWorklet::resolve_config(&MinimaxM4DenseMlpTpWorkletConfig {
            gpu_name: g.to_string(),
            tp_size: tp,
            hidden_size: h,
            intermediate_size: model.intermediate_size,
            max_total_tokens: max_total,
            extra_total_tokens: extra_totals.clone(),
            fused_ag_min_rows: parallel.fused_ag_min_rows,
            fused_rs_min_rows: parallel.fused_rs_min_rows,
            gemm_backends: b.mxfp8_gemm.clone(),
            gemm_dtype: PROJECTION_DTYPE,
            fused_ag_backends: b.fused_ag_gemm.clone(),
            fused_rs_backends: b.cute_gemm_rs.clone(),
            act_backends: b.act.clone(),
            sp_collective_backends: b.sp_collective.clone(),
        }),
        bridge,
    )?;
    // The MoE layers' post_norm is the routed NVFP4 operand's producer
    // (rms_norm_mxfp8 with nvfp4_out), priced by the MoE worklet.
    let moe_attn = attn(
        "moe_layers",
        &MinimaxM4AttnTpWorkletConfig {
            post_norm_in_moe: true,
            ..attn_cfg.clone()
        },
    )?;
    let moe = MinimaxM4MegaMoeEpWorklet::build(
        format!("{name}.moe_layers.moe"),
        MinimaxM4MegaMoeEpWorklet::resolve_config(&MinimaxM4MegaMoeEpWorkletConfig {
            gpu_name: g.to_string(),
            ep_size: ep,
            hidden_size: h,
            moe_intermediate_size: model.moe_intermediate_size,
            num_experts: model.n_routed_experts,
            num_shared_experts: model.n_shared_experts,
            top_k: model.num_experts_per_tok,
            scoring_func: gate_scoring_proxy(&model.scoring_func),
            // Each EP rank enters with its residual shard, or under owner
            // attention with its own rows (before the projection gather).
            max_tokens_per_rank: match parallel.attention {
                AttentionPlacement::HeadParallel
                | AttentionPlacement::DecodeContextParallel { .. }
                | AttentionPlacement::ContextParallel => max_total / tp,
                AttentionPlacement::RequestOwned => parallel.max_step_rows(),
            },
            expert_demand: demand.clone(),
            placement: parallel.expert_placement,
            gate_backends: b.mega_gate.clone(),
            mega_moe_backends: b.mega_moe_nvfp4.clone(),
            fused_shared_backends: b.mega_moe_nvfp4_fused_shared.clone(),
            shared_gemm_backends: b.mxfp8_gemm.clone(),
            shared_gemm_dtype: PROJECTION_DTYPE,
            act_backends: b.act.clone(),
            post_norm_backends: b.post_norm_nvfp4.clone(),
        }),
        bridge,
    )?;

    let aux_gather = (has_tp && parallel.draft_tokens > 0)
        .then(|| {
            atomic(
                &name,
                "aux_gather.row_all_gather",
                row_all_gather(&b, g, tp, h, max_total, &extra_totals),
                RowAllGatherKernel::build,
                bridge,
            )
        })
        .transpose()?;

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
    let final_ag = has_tp
        .then(|| {
            atomic(
                &epi,
                "final_ag",
                row_all_gather(&b, g, tp, h, max_total, &extra_totals),
                RowAllGatherKernel::build,
                bridge,
            )
        })
        .transpose()?;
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
    let batch_sharded_all_to_all = has_tp
        .then(|| {
            atomic(
                &epi,
                "batch_sharded_all_to_all",
                ew(&b, g, 2 * vocab_shard, 2 * vocab_shard),
                ElementwiseKernel::build,
                bridge,
            )
        })
        .transpose()?;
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
    let batch_sharded_gather = has_tp
        .then(|| {
            atomic(
                &epi,
                "batch_sharded_gather",
                ew(&b, g, 8 * (decode_q_len + 2), 8 * (decode_q_len + 2)),
                ElementwiseKernel::build,
                bridge,
            )
        })
        .transpose()?;

    let draft = (parallel.draft_tokens > 0)
        .then(|| DraftStage::build(&name, draft_cfg, &parallel.draft_parallel(), bridge))
        .transpose()?;
    let mut kv_layout = kv_cache_layout_placed(
        model,
        draft_cfg,
        parallel.attn_shards(),
        matches!(
            parallel.attention,
            AttentionPlacement::DecodeContextParallel { .. }
        ),
    );
    if draft.is_none() {
        kv_layout
            .parts
            .retain(|part| part.model != ModelRole::Draft);
    }
    let mut weights = model.weight_layout(
        &MinimaxM4WeightPlacement::tp_dp(tp, dp).redundant(slots - model.n_routed_experts),
    );
    if draft.is_some() {
        weights = weights.with_draft(dspark_draft_weights(draft_cfg, tp, dp));
    }
    let redistribute = match parallel.prefix_redistribution() {
        PrefixRedistribution::None => None,
        PrefixRedistribution::WholePrefix => {
            Some(("prefix_broadcast", ep, FixedCollectiveOp::Broadcast))
        }
        PrefixRedistribution::TierReads => {
            Some(("tier_read_all_gather", tp, FixedCollectiveOp::AllGather))
        }
    };
    let prefix_redistribute = redistribute
        .map(|(suffix, ranks, op)| {
            atomic(
                &name,
                suffix,
                nccl_collective(g, ranks, op),
                FixedCollectiveKernel::build,
                bridge,
            )
        })
        .transpose()?;
    let mut out = MinimaxM4Model {
        name,
        parallel,
        num_dense_layers: model.num_dense_layers(),
        num_moe_layers: model.num_moe_layers(),
        num_aux_layers: draft_cfg.num_aux_layers,
        index_compress_ratio: model.index_compress_ratio,
        prefix_redistribute,
        embed_lookup,
        embed_rs,
        layer0_attn,
        dense_attn,
        dense_mlp,
        moe_attn,
        moe,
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
        weights,
        hisparse: None,
    };
    let tree = out.cost_tree();
    out.n_slots = tree.n_slots();
    out.cost_flat = tree.flatten();
    Ok(out)
}

impl MinimaxM4Model {
    /// Serve the MSA2 shared KV through SGLang HiSparse (module doc): drop
    /// `msa2_kv` from the GPU layout, hold a `buffer_tokens` device buffer
    /// per request in its place (rounded up to whole `sparse_block_size`
    /// blocks, placed as `msa2_kv` was), return the host tier through
    /// [`SpeculativeUnifiedModel::kv_host_offload`], and bill one exposed
    /// host -> device miss copy per attention DP group (under request-owned
    /// attention: per rank, for the requests it owns) per step. Kernels are
    /// unchanged. `top_k` is the model's selection in tokens; the config must
    /// carry a miss table and `gpus_per_node`, and no kernel model.
    pub fn with_hisparse(
        mut self,
        model: &MinimaxM4ModelCfg,
        mut config: HisparseConfig,
    ) -> std::result::Result<Self, BuildError> {
        if !matches!(
            self.parallel.attention,
            AttentionPlacement::HeadParallel | AttentionPlacement::RequestOwned
        ) {
            return Err(fit_failed(
                "MiniMax-M4 HiSparse is modeled for head-parallel and request-owned attention only",
            ));
        }
        let block = model.sparse_block_size;
        config.top_k = model.sparse_topk_blocks * block;
        config.buffer_tokens = config.buffer_tokens.div_ceil(block) * block;
        if config.kernel_model.is_some() {
            return Err(fit_failed(
                "hisparse_kernel_model is a GLM-5.3 B200 fit; MiniMax-M4 prices the miss copy \
                 by bandwidth only",
            ));
        }
        let Some(gpus_per_node) = config.gpus_per_node else {
            return Err(fit_failed(
                "MiniMax-M4 HiSparse needs hisparse_gpus_per_node (GPUs sharing a node's host \
                 DRAM)",
            ));
        };
        if config.miss_table.is_none() {
            return Err(fit_failed(
                "MiniMax-M4 HiSparse needs hisparse_miss_table: no miss curve is measured for \
                 MSA2 block selection",
            ));
        }
        config.validate().map_err(fit_failed)?;
        let Some(index) = self
            .kv_cache_layout
            .parts
            .iter()
            .position(|part| part.name == MSA2_KV_PART)
        else {
            return Err(fit_failed("the KV layout has no msa2_kv part to offload"));
        };
        let kv = self.kv_cache_layout.parts.remove(index);
        let layers = model.num_hidden_layers;
        let ranks = kv.placement.ranks();
        let per_gpu_per_layer = kv.bytes_per_entry / u64::from(ranks) / u64::from(layers);
        if per_gpu_per_layer * u64::from(layers) * u64::from(ranks) != kv.bytes_per_entry {
            return Err(fit_failed(format!(
                "msa2_kv's {} B per token do not split evenly over {ranks} ranks and {layers} \
                 layers",
                kv.bytes_per_entry
            )));
        }
        let offload = config.kv_host_offload(kv.bytes_per_entry, 0, gpus_per_node, ranks as u16);
        self.kv_cache_layout.parts.push(
            KvCachePart::per_request(
                crate::arch::hisparse::DEVICE_BUFFER_PART,
                u64::from(config.buffer_tokens) * kv.one_copy_bytes_per_entry(),
                kv.precision.clone(),
            )
            .placed(kv.placement)
            .not_prefix_reusable(),
        );
        self.hisparse = Some(M4Hisparse {
            config,
            kv_bytes_per_layer_token: per_gpu_per_layer,
            layers,
            offload,
            offloaded_part: kv,
        });
        let tree = self.cost_tree();
        self.n_slots = tree.n_slots();
        self.cost_flat = tree.flatten();
        Ok(self)
    }

    /// The host tier under HiSparse, `None` for a GPU-resident cache.
    pub fn kv_host_offload(&self) -> Option<KvHostOffload> {
        self.hisparse.as_ref().map(|h| h.offload)
    }

    /// One copy per attention DP group, maxed (the groups run concurrently).
    fn dp_max(
        &self,
        b: &mut CostTreeBuilder,
        f: impl FnMut(&mut CostTreeBuilder) -> CostNode,
    ) -> CostNode {
        group_max(self.parallel.dp_size, b, f)
    }

    /// One attention sublayer and the dense FFN after it.
    fn compile_dense_layer(&self, attn: &AttnSublayer, b: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            attn.compile(self.parallel.dp_size, b),
            self.dp_max(b, |b| self.dense_mlp.compile(b)),
        ])
    }

    fn compile_moe_layer(&self, b: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            self.moe_attn.compile(self.parallel.dp_size, b),
            self.moe.compile(b),
        ])
    }

    fn eval_dense_layer(
        &self,
        attn: &AttnSublayer,
        step: &MultiStep,
        shard: bool,
        ev: &mut Evaluator,
    ) {
        attn.eval(step, ev);
        for g in &step.groups {
            self.dense_mlp.eval(
                &MinimaxM4DenseMlpTpWorkletInput {
                    num_tokens: g.num_tokens,
                    shard_tokens: if shard { g.shard_tokens } else { g.num_tokens },
                },
                ev,
            );
        }
    }

    fn eval_moe_layer(&self, step: &MultiStep, ev: &mut Evaluator) {
        self.moe_attn.eval(step, ev);
        self.moe.eval(
            &MinimaxM4MegaMoeEpWorkletInput {
                rank_tokens: step.ep_rank_tokens.clone(),
            },
            ev,
        );
    }

    pub fn cost_tree(&self) -> CostTree {
        let mut b = CostTreeBuilder::new();
        let broadcast = self
            .prefix_redistribute
            .as_ref()
            .map(|op| op.compile(&mut b));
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
            label: "layer_0 [MSA2 + SwiGLU MXFP8]".to_string(),
            child: Box::new(self.compile_dense_layer(&self.layer0_attn, &mut b)),
        };
        let dense_layers = CostNode::Labeled {
            label: format!(
                "dense_layers [x{} MSA2 + SwiGLU MXFP8]",
                self.num_dense_layers - 1
            ),
            child: Box::new(CostNode::Scale {
                n: self.num_dense_layers - 1,
                child: Box::new(self.compile_dense_layer(&self.dense_attn, &mut b)),
            }),
        };
        let moe_layers = CostNode::Labeled {
            label: format!("moe_layers [x{} MSA2 + NVFP4 MegaMoE]", self.num_moe_layers),
            child: Box::new(CostNode::Scale {
                n: self.num_moe_layers,
                child: Box::new(self.compile_moe_layer(&mut b)),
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
        if let Some(h) = &self.hisparse {
            let groups = self.parallel.attn_dp_groups();
            top.push(h.config.compile(&self.name, groups, &mut b));
        }
        b.finish(CostNode::Labeled {
            label: format!(
                "{} (MinimaxM4Model) [TP{} x DP{} {} attention / EP{} NVFP4 MegaMoE; verify width {}]",
                self.name,
                self.parallel.tp_size,
                self.parallel.dp_size,
                match self.parallel.attention {
                    AttentionPlacement::HeadParallel => "head-parallel",
                    AttentionPlacement::RequestOwned => "request-owned",
                    AttentionPlacement::DecodeContextParallel { .. } => "decode context-parallel",
                    AttentionPlacement::ContextParallel => "context-parallel prefill",
                },
                self.parallel.ep_size(),
                self.parallel.draft_tokens + 1
            ),
            child: Box::new(CostNode::Sum(top)),
        })
    }

    fn normalize(&self, input: &SpeculativeArchInput) -> std::result::Result<MultiStep, String> {
        let tp = u32::from(self.parallel.tp_size);
        if input.draft_tokens != self.parallel.draft_tokens {
            return Err(format!(
                "built for {} draft tokens, got {}",
                self.parallel.draft_tokens, input.draft_tokens
            ));
        }
        let owner = self.parallel.attention == AttentionPlacement::RequestOwned;
        let expected = usize::from(self.parallel.attn_dp_groups());
        if input.groups.len() != expected {
            return Err(format!(
                "expected {expected} attention DP group(s), got {}",
                input.groups.len()
            ));
        }
        let decode_q_len = 1 + self.parallel.draft_tokens;
        let mut groups = Vec::with_capacity(expected);
        let mut any_rows = false;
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
            if !prefill_chunks.is_empty()
                && matches!(
                    self.parallel.attention,
                    AttentionPlacement::DecodeContextParallel { .. }
                )
            {
                return Err(
                    "decode context parallelism runs decode rows only, got a prefill chunk".into(),
                );
            }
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
            any_rows |= raw_tokens > 0;
            let num_tokens = graph_padded(&self.parallel.cudagraph_capture_sizes, raw_tokens);
            // Under owner attention each input group is one rank's own step.
            let row_div = if owner { 1 } else { tp };
            let shard_tokens = num_tokens.div_ceil(row_div);
            let requests = group.request_count();
            let mean_context = if requests == 0 {
                0
            } else {
                (ctx_sum / u64::from(requests)) as u32
            };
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
        if !any_rows {
            return Err("an iteration must carry at least one token".into());
        }
        let hisparse = match &self.hisparse {
            None => Vec::new(),
            Some(h) => input
                .groups
                .iter()
                .map(|group| {
                    let kv_lens: Vec<u32> =
                        group.decode_requests.iter().map(|d| d.kv_len).collect();
                    h.config
                        .rank_step(&kv_lens, decode_q_len, h.kv_bytes_per_layer_token, h.layers)
                })
                .collect(),
        };
        if owner {
            // Each EP rank enters the MoE layers with its own rows; each
            // projection group gathers its `tp` owners.
            let ep_rank_tokens = groups.iter().map(|g| g.num_tokens).collect();
            let groups = groups.chunks(tp as usize).map(merge_owner_steps).collect();
            return Ok(MultiStep {
                groups,
                ep_rank_tokens,
                hisparse,
                context_parallel: Default::default(),
                redistributed_prefixes: Vec::new(),
            });
        }
        let ep_rank_tokens = groups
            .iter()
            .flat_map(|g| std::iter::repeat_n(g.shard_tokens, tp as usize))
            .collect();
        Ok(MultiStep {
            groups,
            ep_rank_tokens,
            hisparse,
            context_parallel: Default::default(),
            redistributed_prefixes: Vec::new(),
        })
    }

    /// One collective per prefix (every KV part of its tokens, one copy); the
    /// slot logs their bytes together. A broadcast carries the whole copy, an
    /// all-gather one rank's share, in pieces no larger than the measured grid.
    fn eval_prefix_redistribute(&self, prefixes: &[u32], ev: &mut Evaluator) {
        let Some(op) = &self.prefix_redistribute else {
            return;
        };
        let (mut total, mut bytes) = (LeafMetrics::ZERO, 0);
        for &tokens in prefixes {
            let parts = self.kv_cache_layout.parts.iter();
            let copy: u64 = parts.map(|p| p.one_copy_bytes_at(u64::from(tokens))).sum();
            let (bytes_per_peer, piece) = match self.parallel.prefix_redistribution() {
                PrefixRedistribution::TierReads => (
                    copy.div_ceil(u64::from(self.parallel.tp_size)),
                    MAX_ALL_GATHER_BYTES,
                ),
                _ => (copy, u64::MAX),
            };
            let mut left = bytes_per_peer;
            while left > 0 {
                let bytes_per_peer = left.min(piece);
                total.add_fanin(
                    op.kernel
                        .eval(&FixedCollectiveKernelInput { bytes_per_peer }),
                );
                left -= bytes_per_peer;
            }
            bytes += bytes_per_peer;
        }
        ev.push(total, || {
            FixedCollectiveKernelInput {
                bytes_per_peer: bytes,
            }
            .into()
        });
    }

    fn eval_step(&self, step: &MultiStep, ev: &mut Evaluator) {
        self.eval_prefix_redistribute(&step.redistributed_prefixes, ev);
        let tp = u32::from(self.parallel.tp_size);
        let sp_coll = |g: &GroupStep| MoeEpCollectiveKernelInput {
            per_rank_tokens: g.per_rank_rows.clone(),
        };
        for g in &step.groups {
            let zero = g.num_tokens == 0;
            push(
                &self.embed_lookup,
                ElementwiseKernelInput {
                    num_tokens: g.num_tokens,
                },
                zero,
                ev,
            );
            if let Some(rs) = &self.embed_rs {
                push(rs, sp_coll(g), zero, ev);
            }
        }
        self.eval_dense_layer(&self.layer0_attn, step, true, ev);
        self.eval_dense_layer(&self.dense_attn, step, true, ev);
        self.eval_moe_layer(step, ev);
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
            let local_r = if zero_l {
                0
            } else {
                g.requests.div_ceil(tp).max(1)
            };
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
                push(
                    gather,
                    ElementwiseKernelInput {
                        num_tokens: local_r,
                    },
                    zero_l,
                    ev,
                );
            }
        }
        if let Some(draft) = &self.draft {
            for group in &step.groups {
                draft.eval(&group.draft, ev);
            }
        }
        for &rank in &step.hisparse {
            push_rank_step(rank, ev);
        }
    }

    fn eval_checked(
        &self,
        step: &MultiStep,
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
        assert_eq!(
            ev.filled(),
            self.n_slots,
            "eval must fill every compiled slot"
        );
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
        self.eval_checked(&step, slots, scratch, None)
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
        let total = self.eval_checked(&step, slots, scratch, Some(inputs));
        assert_eq!(
            inputs.len(),
            self.n_slots,
            "slot inputs must align with compiled slots"
        );
        total
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.cost_tree().manifest()
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn weight_layout(&self) -> Option<WeightLayout> {
        Some(self.weights.clone())
    }

    /// Under HiSparse a hand-off's `msa2_kv` lands in host DRAM, where every
    /// context token's KV lives: the receiver takes it as the GPU layout had
    /// it. The draft's window is state the decode builds itself
    /// ([`draft_window_state`]).
    fn handoff_receiver_layout(&self) -> KvCacheLayout {
        let layout = match &self.hisparse {
            Some(h) => self
                .kv_cache_layout
                .clone()
                .with_part(h.offloaded_part.clone()),
            None => self.kv_cache_layout.clone(),
        };
        draft_window_state(layout)
    }

    fn kv_host_offload(&self) -> Option<KvHostOffload> {
        MinimaxM4Model::kv_host_offload(self)
    }

    fn max_model_len(&self) -> u32 {
        self.parallel.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        self.parallel.ep_size()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.parallel.attn_dp_groups()
    }

    fn num_attn_shards(&self) -> u16 {
        self.parallel.attn_shards()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::arch::contract::{
        ArchGroupInput, IterwiseUnifiedModel, SpeculativeArchGroupInput, SpeculativeDecodeInput,
        UnifiedArchInput,
    };
    use crate::timing::routing::RoutingDistribution;

    fn repo_root() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
    }

    pub(crate) fn load_target() -> MinimaxM4ModelCfg {
        MinimaxM4ModelCfg::from_json(&repo_root().join("model/config/minimax_m4.json")).unwrap()
    }

    pub(crate) fn load_draft() -> ErgoDsparkCfg {
        ErgoDsparkCfg::from_json(&repo_root().join("model/config/minimax_m4_dspark.json")).unwrap()
    }

    pub(crate) fn parallel(tp: u16, dp: u16) -> MinimaxM4Parallel {
        MinimaxM4Parallel {
            tp_size: tp,
            dp_size: dp,
            gpu_name: "NVIDIA B300".to_string(),
            max_model_len: 262_144,
            max_batch_tokens: 8192,
            cudagraph_capture_sizes: vec![],
            draft_tokens: 7,
            fused_ag_min_rows: u32::MAX,
            fused_rs_min_rows: u32::MAX,
            attention_prologue: AttentionPrologue::Fused,
            indexer_split: IndexerSplit::Replicated,
            attention: AttentionPlacement::HeadParallel,
            draft_nccl_all_reduce: false,
            expert_placement: SlotPlacement::Contiguous,
            backends: MinimaxM4Backends::default(),
        }
    }

    pub(crate) fn demand(m: &MinimaxM4ModelCfg) -> ExpertDemand {
        ExpertDemand::popularity(
            &RoutingDistribution::uniform(m.n_routed_experts),
            m.num_moe_layers(),
        )
    }

    pub(crate) fn build_with(p: MinimaxM4Parallel) -> MinimaxM4Model {
        let m = load_target();
        let d = load_draft();
        let bridge = PerfApiBridge::structure_only();
        build(
            format!("m4_tp{}_dp{}", p.tp_size, p.dp_size),
            &m,
            &d,
            p,
            &demand(&m),
            &bridge,
        )
        .unwrap()
    }

    fn spec_input(
        dp: usize,
        k: u32,
        decodes: u32,
        kv: u32,
        prefill: Option<(u32, u32)>,
    ) -> SpeculativeArchInput {
        let group = || {
            let decode_requests: Vec<SpeculativeDecodeInput> = (0..decodes)
                .map(|_| SpeculativeDecodeInput {
                    kv_len: kv,
                    query_len: k + 1,
                    committed_rows: 1,
                })
                .collect();
            let prefill_chunk_pairs: Vec<(u32, u32)> = prefill.into_iter().collect();
            let prefill_tokens: u32 = prefill_chunk_pairs.iter().map(|p| p.1).sum();
            SpeculativeArchGroupInput {
                batch_tokens: prefill_tokens + (k + 1) * decodes,
                prefill_tokens,
                decode_tokens: (k + 1) * decodes,
                prefill_chunk_pairs,
                decode_requests,
                total_kv_len: kv * decodes,
            }
        };
        SpeculativeArchInput {
            draft_tokens: k,
            groups: (0..dp).map(|_| group()).collect(),
            tokens_per_source_rank: vec![],
            dsa_cp: Vec::new(),
        }
    }

    /// Every slot's name with its evaluated input, for one step.
    fn slot_inputs(
        model: &MinimaxM4Model,
        input: &SpeculativeArchInput,
    ) -> Vec<(String, serde_json::Value)> {
        let manifest = model.cost_tree().manifest();
        let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        model.check_input(input).unwrap();
        model.eval_speculative_iter_with_inputs(input, &mut slots, &mut scratch, &mut inputs);
        assert_eq!(inputs.len(), manifest.slots.len());
        manifest
            .slots
            .into_iter()
            .zip(inputs)
            .map(|(slot, inp)| (slot.name, serde_json::to_value(&inp).unwrap()))
            .collect()
    }

    fn input_of(slots: &[(String, serde_json::Value)], suffix: &str) -> Option<serde_json::Value> {
        slots
            .iter()
            .find(|(name, _)| name.ends_with(suffix))
            .map(|(_, v)| v.clone())
    }

    #[test]
    fn config_reproduces_the_reports_parameter_counts() {
        let m = load_target();
        assert_eq!((m.num_dense_layers(), m.num_moe_layers()), (4, 64));
        // Report: 2.74T total, 66B active (dense intermediate 20480 as released).
        let total = m.total_params() as f64 / 1e12;
        let active = m.active_params() as f64 / 1e9;
        assert!((total - 2.74).abs() < 0.01, "total {total:.3}T");
        assert!((active - 66.0).abs() < 0.5, "active {active:.2}B");
        let d = load_draft();
        assert_eq!(
            (d.num_hidden_layers, d.block_size, d.num_aux_layers),
            (5, 7, 5)
        );
        assert_eq!(d.layer_dtype, DType::Mxfp8E4m3);
    }

    /// EPLB: each rank holds `(E + R) / ep` whole NVFP4 expert slots.
    #[test]
    fn redundant_experts_add_whole_slots_to_each_ranks_weights() {
        let m = load_target();
        let slot = u64::from(m.num_moe_layers()) * nvfp4_expert_bytes(m.expert_params());
        for ep in [8u32, 32, 64] {
            let base = m.per_gpu_weight_bytes(1, ep, 0);
            for r in [ep, 2 * ep] {
                assert_eq!(
                    m.per_gpu_weight_bytes(1, ep, r) - base,
                    u64::from(r / ep) * slot,
                    "ep {ep} r {r}"
                );
            }
        }
        assert_eq!(
            m.per_gpu_weight_bytes(1, 32, 0) - m.per_gpu_weight_bytes(1, 64, 0),
            (384 / 32 - 384 / 64) * slot
        );
    }

    #[test]
    fn expert_placement_follows_the_dsv41_keys() {
        assert_eq!(expert_placement(0, false), SlotPlacement::Contiguous);
        assert_eq!(
            expert_placement(32, false),
            SlotPlacement::Eplb { num_redundant: 32 }
        );
        assert_eq!(
            expert_placement(64, true),
            SlotPlacement::ForcedBalance { num_redundant: 64 }
        );
    }

    /// EP64 with 64 redundant slots holds 7 slots a rank; 32 redundant (416
    /// slots) do not split over 64 ranks and are refused.
    #[test]
    fn redundant_slots_must_split_over_the_ep_group() {
        let m = load_target();
        let d = load_draft();
        let bridge = PerfApiBridge::structure_only();
        let at = |r: u32| {
            build(
                "m4".into(),
                &m,
                &d,
                MinimaxM4Parallel {
                    expert_placement: expert_placement(r, false),
                    ..parallel(1, 64)
                },
                &demand(&m),
                &bridge,
            )
        };
        let model = at(64).unwrap();
        let manifest = model.cost_tree().manifest();
        let mega = manifest
            .slots
            .iter()
            .find(|s| s.kind == "mega_moe")
            .unwrap();
        assert_eq!(mega.kernel_config["num_experts"], 448);
        assert!(matches!(at(32), Err(BuildError::FitFailed { .. })));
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
        assert_eq!(tp8.parts[1].per_gpu_bytes_per_entry(), 68.0 * 72.0);
        // The draft's one KV head (K and V, 256-d BF16) is replicated on every
        // TP rank and kept out of the shared pool.
        assert_eq!(
            tp8.parts[2].per_gpu_bytes_per_entry(),
            5.0 * 2.0 * 256.0 * 2.0
        );
        assert_eq!(tp8.parts[2].overhead.stored_in, PartStorage::OwnPool);
        let dp = kv_cache_layout(&m, &d, 1);
        dp.check_placement(1).unwrap();
        assert_eq!(dp.parts[0].per_gpu_bytes_per_entry(), 68.0 * 256.0);
        // A target-only model holds no draft part.
        let target = build_with(MinimaxM4Parallel {
            draft_tokens: 0,
            ..parallel(1, 8)
        });
        assert_eq!(
            SpeculativeUnifiedModel::kv_cache_layout(&target)
                .parts
                .len(),
            2
        );
    }

    #[test]
    fn tp_and_dp_build_and_evaluate_every_slot() {
        for (tp, dp) in [(8u16, 1u16), (1, 8), (1, 1)] {
            let p = MinimaxM4Parallel {
                attention_prologue: if tp > 1 {
                    AttentionPrologue::Separate
                } else {
                    AttentionPrologue::Fused
                },
                fused_ag_min_rows: 0,
                fused_rs_min_rows: 0,
                ..parallel(tp, dp)
            };
            let model = build_with(p);
            assert_eq!(model.gpus_per_replica(), tp * dp);
            assert_eq!(model.num_attn_dp_groups(), dp);
            assert_eq!(model.num_attn_shards(), tp);
            for input in [
                spec_input(dp as usize, 7, 16, 32_768, None),
                spec_input(dp as usize, 7, 4, 8192, Some((4096, 4096))),
            ] {
                slot_inputs(&model, &input);
            }
        }
    }

    #[test]
    fn tp8_has_sp_collectives_and_dp8_has_none() {
        let kinds = |m: &MinimaxM4Model| -> Vec<String> {
            m.cost_tree()
                .manifest()
                .slots
                .iter()
                .map(|s| s.kind.clone())
                .collect()
        };
        let k8 = kinds(&build_with(MinimaxM4Parallel {
            attention_prologue: AttentionPrologue::Separate,
            ..parallel(8, 1)
        }));
        let k1 = kinds(&build_with(parallel(1, 8)));
        assert!(k8.iter().any(|k| k == "row_all_gather"), "{k8:?}");
        assert!(!k1.iter().any(|k| k == "row_all_gather"));
        assert!(k1.iter().any(|k| k == "mega_moe"));
    }

    /// The fused prologue writes the index keys, so no attention sublayer
    /// prices the indexer's own key compression or store.
    #[test]
    fn fused_prologue_leaves_the_indexer_no_key_leaves() {
        let names = |p: AttentionPrologue| -> Vec<String> {
            build_with(MinimaxM4Parallel {
                attention_prologue: p,
                ..parallel(1, 8)
            })
            .cost_tree()
            .manifest()
            .slots
            .into_iter()
            .map(|s| s.name)
            .collect()
        };
        let fused = names(AttentionPrologue::Fused);
        let separate = names(AttentionPrologue::Separate);
        for leaf in [
            "indexer.k_compress",
            "indexer.k_compress_decode",
            "indexer.k_store",
            ".qk_norm_rope_kv_write",
        ] {
            assert!(!fused.iter().any(|s| s.ends_with(leaf)), "{leaf}");
            assert!(separate.iter().any(|s| s.ends_with(leaf)), "{leaf}");
        }
        assert!(fused
            .iter()
            .any(|s| s.ends_with("attn.qk_norm_rope_fp8_kv_write_pooled_index")));
    }

    /// The MegaMoE grid's token axis covers the rows an EP rank enters with
    /// (the residual shard of the group budget), at EP16 through EP64.
    #[test]
    fn mega_moe_grid_covers_the_expert_input_rank() {
        for ep in [16u16, 32, 64] {
            for tp in [1u16, 8] {
                let model = build_with(MinimaxM4Parallel {
                    attention_prologue: AttentionPrologue::Separate,
                    ..parallel(tp, ep / tp)
                });
                let manifest = model.cost_tree().manifest();
                let expert = manifest
                    .slots
                    .iter()
                    .find(|slot| slot.kind == "mega_moe")
                    .unwrap();
                assert_eq!(
                    expert.kernel_config["max_tokens_per_rank"],
                    8192 / u32::from(tp),
                    "ep {ep} tp {tp}"
                );
                assert_eq!(expert.kernel_config["ep_size"], u32::from(ep));
                // Wider than one profiling node: measured on an 8-rank rig.
                assert_eq!(expert.kernel_config["profiled_ep_size"], 8);
            }
        }
    }

    /// MegaMoE is priced on every EP rank's rows: the busiest rank and the
    /// group total, not the busiest rank alone.
    #[test]
    fn mega_moe_sees_every_ranks_rows() {
        let model = build_with(parallel(1, 4));
        let mut input = spec_input(4, 7, 1, 8192, None);
        input.groups[0] = spec_input(1, 7, 8, 8192, None).groups.remove(0);
        let slots = slot_inputs(&model, &input);
        let mega = input_of(&slots, "moe_layers.moe.mega_moe").unwrap();
        assert_eq!(mega["num_tokens"], 64);
        assert_eq!(mega["group_tokens"], 64 + 3 * 8);
        assert_eq!(mega["min_tokens"], 8);
    }

    /// `indexer_split = rows`: the indexer's selection sees the last rank's
    /// slice (ceil(rows / 8) at full context, plus its decode requests), the
    /// keys stay whole, and the block ids are all-gathered.
    #[test]
    fn tp8_rows_indexer_split_scores_a_slice_and_gathers_block_ids() {
        let input = spec_input(1, 7, 4, 8192, Some((4096, 4096)));
        let slots_of = |split| {
            slot_inputs(
                &build_with(MinimaxM4Parallel {
                    indexer_split: split,
                    attention_prologue: AttentionPrologue::Separate,
                    ..parallel(8, 1)
                }),
                &input,
            )
        };
        let replicated = slots_of(IndexerSplit::Replicated);
        let rows = slots_of(IndexerSplit::Rows);
        // Three attention sublayers (layer 0, dense, MoE) gain one gather each.
        assert_eq!(rows.len(), replicated.len() + 3);
        assert!(input_of(&replicated, "indexer_select_ag").is_none());
        let prefill = |slots: &[(String, serde_json::Value)]| {
            input_of(slots, "moe_layers.attn.indexer.prefill_fused").unwrap()
        };
        assert_eq!(
            prefill(&replicated),
            serde_json::json!({"num_queries": 4096, "context_len": 8192})
        );
        assert_eq!(
            prefill(&rows),
            serde_json::json!({"num_queries": 512, "context_len": 8192})
        );
        for split in [&replicated, &rows] {
            assert_eq!(
                input_of(split, "moe_layers.attn.indexer.k_compress").unwrap()["num_tokens"],
                4096
            );
        }
        // Rank 7 is the busiest: 512 prefill rows + one 8-row decode request,
        // 128 int32 block ids each, per peer block.
        assert_eq!(
            input_of(&rows, "moe_layers.attn.indexer_select_ag").unwrap()["bytes_per_peer"],
            (512 + 8) * 128 * 4
        );
    }

    /// DSpark may verify k < block_size tokens: the target verifies k + 1 rows
    /// per request and the draft runs k query rows per request; k > block_size
    /// is refused.
    #[test]
    fn dspark_verify_depth_sizes_target_and_draft_rows() {
        let m = load_target();
        let d = load_draft();
        let bridge = PerfApiBridge::structure_only();
        let requests = 16u32;
        for k in 1..=d.block_size {
            let model = build_with(MinimaxM4Parallel {
                draft_tokens: k,
                ..parallel(1, 1)
            });
            let slots = slot_inputs(&model, &spec_input(1, k, requests, 32_768, None));
            let attn = input_of(&slots, "draft.layers.attention").unwrap();
            assert_eq!(
                (attn["q_len"].as_u64(), attn["num_requests"].as_u64()),
                (Some(k.into()), Some(requests.into()))
            );
            assert_eq!(
                input_of(&slots, "draft.lm_head").unwrap()["m"],
                requests * k
            );
            assert_eq!(
                input_of(&slots, "draft.fc").unwrap()["m"],
                requests * (k + 1)
            );
            assert_eq!(
                input_of(&slots, "moe_layers.attn.attn_decode").unwrap()["num_rows"],
                requests * (k + 1)
            );
        }
        let p = MinimaxM4Parallel {
            draft_tokens: d.block_size + 1,
            ..parallel(1, 1)
        };
        assert!(build("x".into(), &m, &d, p, &demand(&m), &bridge).is_err());
    }

    pub(crate) fn owner(tp: u16, dp: u16) -> MinimaxM4Parallel {
        MinimaxM4Parallel {
            attention: AttentionPlacement::RequestOwned,
            draft_nccl_all_reduce: tp == 4,
            ..parallel(tp, dp)
        }
    }

    /// Owner g8 (one group of 8) and g4 (two groups of 4): one scheduler
    /// group per rank, the whole request on its owner, every slot evaluated
    /// for decode, mixed and ragged (idle-owner) steps, with and without the
    /// draft.
    #[test]
    fn owner_builds_and_evaluates_every_slot() {
        for (tp, dp) in [(8u16, 1u16), (4, 2)] {
            for k in [7u32, 0] {
                let model = build_with(MinimaxM4Parallel {
                    draft_tokens: k,
                    ..owner(tp, dp)
                });
                assert_eq!(model.gpus_per_replica(), 8);
                assert_eq!(model.num_attn_dp_groups(), 8);
                assert_eq!(model.num_attn_shards(), 1);
                let mut ragged = spec_input(8, k, 2, 65_536, None);
                for g in [1, 2, 5] {
                    ragged.groups[g] = spec_input(1, k, 0, 0, Some((0, 64))).groups.remove(0);
                }
                // An idle owner.
                ragged.groups[3] = spec_input(1, k, 0, 0, None).groups.remove(0);
                for input in [
                    spec_input(8, k, 16, 32_768, None),
                    spec_input(8, k, 4, 8192, Some((4096, 4096))),
                    ragged,
                ] {
                    slot_inputs(&model, &input);
                }
            }
        }
    }

    /// Every owner of a projection group can fill its own budget in one step,
    /// so the group's collectives are measured up to all of them together.
    #[test]
    fn owner_collectives_cover_a_step_with_every_budget_full() {
        for (tp, dp) in [(8u16, 1u16), (4, 2)] {
            let model = build_with(MinimaxM4Parallel {
                draft_tokens: 0,
                ..owner(tp, dp)
            });
            let budget = model.parallel.max_batch_tokens;
            let slots = slot_inputs(&model, &spec_input(8, 0, 0, 0, Some((0, budget))));
            let mut checked = 0;
            for slot in model.cost_log_manifest().slots {
                let Some(cap) = slot.kernel_config["max_total_tokens"].as_u64() else {
                    continue;
                };
                let Some(input) = input_of(&slots, &slot.name) else {
                    continue;
                };
                let Some(ranks) = input["per_rank_tokens"].as_array() else {
                    continue;
                };
                let rows: u64 = ranks.iter().map(|r| r.as_u64().unwrap()).sum();
                assert!(rows <= cap, "{}: {rows} rows over {cap}", slot.name);
                assert_eq!(cap, u64::from(budget) * u64::from(tp), "{}", slot.name);
                checked += u32::from(rows == cap);
            }
            assert!(checked > 0, "no collective saw the full group");
        }
    }

    /// The owner holds its requests' whole KV and index cache: one shard, no
    /// replication, the same per-entry bytes as one DP rank.
    #[test]
    fn owner_kv_layout_places_each_request_on_one_rank() {
        let model = build_with(owner(8, 1));
        let layout = SpeculativeUnifiedModel::kv_cache_layout(&model);
        layout.check_placement(1).unwrap();
        assert_eq!(layout.parts[0].name, "msa2_kv");
        assert_eq!(layout.parts[0].per_gpu_bytes_per_entry(), 68.0 * 256.0);
        assert_eq!(layout.parts[1].per_gpu_bytes_per_entry(), 68.0 * 72.0);
        assert_eq!(
            layout.parts[2].per_gpu_bytes_per_entry(),
            5.0 * 2.0 * 256.0 * 2.0
        );
    }

    /// Owners run their own rows: the projections and collectives see the
    /// group's ragged rows, the attention core each owner's requests, and
    /// MegaMoE each owner's rows on its own EP rank (budget: one owner's
    /// step, not a residual shard).
    #[test]
    fn owner_steps_split_by_rank() {
        let model = build_with(owner(8, 1));
        let mut input = spec_input(8, 7, 0, 0, None);
        input.groups[0] = spec_input(1, 7, 4, 8192, None).groups.remove(0);
        input.groups[6] = spec_input(1, 7, 1, 8192, None).groups.remove(0);
        let slots = slot_inputs(&model, &input);
        assert_eq!(
            input_of(&slots, "moe_layers.attn.ag").unwrap()["per_rank_tokens"],
            serde_json::json!([32, 0, 0, 0, 0, 0, 8, 0])
        );
        assert_eq!(input_of(&slots, "moe_layers.attn.q_proj").unwrap()["m"], 40);
        assert_eq!(
            input_of(&slots, "moe_layers.attn.in_norm").unwrap()["m"],
            32
        );
        // The first owner core is rank 0's: its 4 requests at all 128 heads.
        assert_eq!(
            input_of(&slots, "moe_layers.attn.attn_decode").unwrap()["num_rows"],
            32
        );
        let mega = input_of(&slots, "moe_layers.moe.mega_moe").unwrap();
        assert_eq!(mega["num_tokens"], 32);
        assert_eq!(mega["group_tokens"], 40);
        let manifest = model.cost_tree().manifest();
        let expert = manifest
            .slots
            .iter()
            .find(|s| s.kind == "mega_moe")
            .unwrap();
        assert_eq!(expert.kernel_config["max_tokens_per_rank"], 8192);
        // The draft runs over the projection group's union of requests.
        assert_eq!(input_of(&slots, "draft.fc").unwrap()["m"], 40);
    }

    /// `draft_nccl_all_reduce` drops the fused all-reduce + norm launch: every
    /// draft TP all-reduce is an NCCL all-reduce, small steps included.
    #[test]
    fn draft_nccl_all_reduce_prices_every_draft_all_reduce_on_nccl() {
        let kinds = |nccl: bool| -> Vec<(String, String)> {
            build_with(MinimaxM4Parallel {
                draft_nccl_all_reduce: nccl,
                ..owner(4, 2)
            })
            .cost_tree()
            .manifest()
            .slots
            .into_iter()
            .filter(|s| s.name.contains(".draft."))
            .map(|s| (s.name, s.kind))
            .collect()
        };
        let fused = kinds(false);
        let nccl = kinds(true);
        assert!(fused.iter().any(|(_, k)| k == "all_reduce_fusion"));
        assert!(!nccl.iter().any(|(_, k)| k == "all_reduce_fusion"));
        assert!(nccl
            .iter()
            .any(|(n, k)| n.ends_with("attn_all_reduce_large") && k == "all_reduce"));
        let model = build_with(owner(4, 2));
        let slots = slot_inputs(&model, &spec_input(8, 7, 1, 8192, None));
        let ar = input_of(&slots, "attn_all_reduce_large").unwrap();
        assert!(ar["message_size_bytes"].as_u64().unwrap() > 0, "{ar}");
    }

    pub(crate) fn context_parallel(tp: u16) -> MinimaxM4Parallel {
        MinimaxM4Parallel {
            draft_tokens: 0,
            attention: AttentionPlacement::ContextParallel,
            ..parallel(tp, 8 / tp)
        }
    }

    fn cp_batch(chunks: &[(u32, u32)], broadcast: &[u32]) -> UnifiedArchInput {
        let rows = chunks.iter().map(|c| c.1).sum();
        UnifiedArchInput {
            groups: vec![ArchGroupInput {
                prefill_chunk_pairs: chunks.to_vec(),
                batch_tokens: rows,
                prefill_tokens: rows,
                ..Default::default()
            }],
            redistributed_prefix_tokens: broadcast.to_vec(),
            ..Default::default()
        }
    }

    fn cp_slot_inputs(
        model: &MinimaxM4TargetModel,
        batch: &UnifiedArchInput,
    ) -> Vec<(String, serde_json::Value)> {
        let mut inputs = Vec::new();
        model.eval_iter_with_inputs(batch, &mut Vec::new(), &mut Vec::new(), &mut inputs);
        let slots = model.cost_log_manifest().slots;
        assert_eq!(inputs.len(), slots.len());
        slots
            .into_iter()
            .zip(&inputs)
            .map(|(s, i)| (s.name, serde_json::to_value(i).unwrap()))
            .collect()
    }

    /// One 8192-row chunk after a 64K prefix at every projection width: the
    /// prefix is broadcast once at its KV + index bytes, each rank attends its
    /// own 1024-row segment, and the exchanges carry the slices the width
    /// leaves off-rank.
    #[test]
    fn cp_prefill_splits_a_chunk_over_eight_ranks() {
        for tp in [1u16, 2, 4, 8] {
            let model = MinimaxM4TargetModel(build_with(context_parallel(tp)));
            assert_eq!(model.gpus_per_replica(), 8);
            assert_eq!(model.num_attn_dp_groups(), 1);
            assert_eq!(model.num_attn_shards(), 8);
            assert_eq!(
                model.prefix_redistribution(),
                PrefixRedistribution::WholePrefix
            );
            for first in [true, false] {
                let broadcast: &[u32] = if first { &[65_536] } else { &[] };
                let slots = cp_slot_inputs(&model, &cp_batch(&[(65_536, 8192)], broadcast));
                let values = |suffix: &str, key: &str| -> Vec<u64> {
                    slots
                        .iter()
                        .filter(|(name, _)| name.ends_with(suffix))
                        .map(|(_, v)| v[key].as_u64().unwrap())
                        .collect()
                };
                // 68 layers x (256 B KV + 72 B index key per 4 tokens).
                let prefix_bytes = if first { 65_536 * 68 * (256 + 18) } else { 0 };
                assert_eq!(
                    values(".prefix_broadcast", "bytes_per_peer"),
                    [prefix_bytes]
                );
                assert_eq!(
                    values(".new_kv_all_gather", "bytes_per_peer"),
                    [1024 * 274; 3]
                );
                let exchanges = if tp == 1 { 0 } else { 3 * 8 / usize::from(tp) };
                let heads = 128 / u64::from(tp);
                assert_eq!(
                    values(".q_to_rows", "bytes_per_peer"),
                    vec![1024 * heads * 256; exchanges]
                );
                assert_eq!(
                    values(".o_to_heads", "bytes_per_peer"),
                    vec![1024 * heads * 192; exchanges]
                );
                let attention = "layer_0.attn.attn_prefill";
                assert_eq!(values(attention, "num_rows"), [1024; 8]);
                assert_eq!(
                    values(attention, "context_len"),
                    (1..=8).map(|i| 65_536 + i * 1024).collect::<Vec<_>>()
                );
                let mega = input_of(&slots, "moe_layers.moe.mega_moe").unwrap();
                assert_eq!(mega["num_tokens"], 1024);
                assert_eq!(mega["group_tokens"], 8192);
                // One sampled row, on the last group.
                let lm_head = values(".lm_head", "m");
                assert_eq!(lm_head.iter().sum::<u64>(), 1);
                assert_eq!(lm_head.last(), Some(&1));
            }
        }
    }

    /// A TP group gathers what it read from the host tiers, each rank its
    /// 1/8 share, in pieces of the measured grid; DP and the owner layout keep
    /// one copy per partition and gather nothing.
    #[test]
    fn a_tp_prefill_gathers_its_tier_reads() {
        let target = |p| {
            MinimaxM4TargetModel(build_with(MinimaxM4Parallel {
                draft_tokens: 0,
                ..p
            }))
        };
        let model = target(parallel(8, 1));
        assert_eq!(
            model.prefix_redistribution(),
            PrefixRedistribution::TierReads
        );
        for read in [0u32, 100_000, 200_000] {
            let reads: Vec<u32> = (read > 0).then_some(read).into_iter().collect();
            let slots = cp_slot_inputs(&model, &cp_batch(&[(200_000, 4096)], &reads));
            let (_, input) = slots
                .iter()
                .find(|(name, _)| name.ends_with(".tier_read_all_gather"))
                .unwrap();
            assert_eq!(input["bytes_per_peer"], u64::from(read) * 68 * 274 / 8);
        }
        // More than the request's prefix cannot have been read.
        assert!(model
            .check_input(&cp_batch(&[(200_000, 4096)], &[200_001]))
            .is_err());
        for p in [parallel(1, 8), owner(8, 1), owner(4, 2)] {
            let model = target(p);
            assert_eq!(model.prefix_redistribution(), PrefixRedistribution::None);
            assert!(model
                .cost_log_manifest()
                .slots
                .iter()
                .all(|slot| !slot.name.contains("tier_read")));
        }
    }

    /// Every rank holds a request's whole KV and index cache; a chunk's
    /// collectives are measured at its balanced group total.
    #[test]
    fn cp_prefill_replicates_the_cache_and_measures_full_chunks() {
        for tp in [1u16, 2, 4, 8] {
            let model = MinimaxM4TargetModel(build_with(context_parallel(tp)));
            let layout = model.kv_cache_layout();
            layout.check_placement(8).unwrap();
            let per_gpu: Vec<f64> = layout
                .parts
                .iter()
                .map(|p| p.per_gpu_bytes_per_entry())
                .collect();
            assert_eq!(per_gpu, [68.0 * 256.0, 68.0 * 72.0]);
            for slot in model.cost_log_manifest().slots {
                let c = &slot.kernel_config;
                if c["max_total_tokens"].is_u64() {
                    let total = 1024 * u64::from(tp);
                    assert_eq!(c["max_total_tokens"], total, "{}", slot.name);
                    assert_eq!(
                        c["extra_total_tokens"],
                        serde_json::json!([total]),
                        "{}",
                        slot.name
                    );
                }
            }
        }
    }

    #[test]
    fn cp_prefill_refuses_what_it_does_not_run() {
        let model = MinimaxM4TargetModel(build_with(context_parallel(8)));
        // Uneven chunks, one shorter than the ranks: every slot evaluates.
        let short = [(7, 17), (8, 1), (123, 3)];
        cp_slot_inputs(&model, &cp_batch(&short, &[8, 123]));
        let refused = |batch: &UnifiedArchInput| model.check_input(batch).is_err();
        assert!(refused(&cp_batch(&short, &[99])), "no such prefix");
        assert!(refused(&cp_batch(&short, &[8, 8])), "one request each");
        assert!(refused(&cp_batch(&[(0, 8)], &[0])), "nothing resident");
        assert!(refused(&cp_batch(&[(0, 8193)], &[])), "over budget");
        assert!(refused(&cp_batch(&[(0, 0)], &[])), "no rows");
        assert!(refused(&cp_batch(&[(1 << 20, 1)], &[])), "over the context");
        let mut decode = cp_batch(&short, &[]);
        decode.groups[0].decode_kv_lens = vec![100];
        assert!(refused(&decode), "decode rows");
        let (m, d) = (load_target(), load_draft());
        let drafting = MinimaxM4Parallel {
            draft_tokens: 7,
            ..context_parallel(8)
        };
        let bridge = PerfApiBridge::structure_only();
        assert!(build("x".into(), &m, &d, drafting, &demand(&m), &bridge).is_err());
    }

    pub(crate) fn dcp(tp: u16, dp: u16) -> MinimaxM4Parallel {
        MinimaxM4Parallel {
            attention: AttentionPlacement::DecodeContextParallel {
                exchange: DcpExchange::Fused { sync_ns: 20_340 },
            },
            attention_prologue: AttentionPrologue::Separate,
            ..parallel(tp, dp)
        }
    }

    /// DCP8: one scheduler group over eight ranks, each holding 1/8 of every
    /// request's KV and index keys; the MoE side enters as under TP.
    #[test]
    fn dcp_shards_context_and_evaluates_every_slot() {
        let model = build_with(dcp(8, 1));
        assert_eq!(
            (
                model.gpus_per_replica(),
                model.num_attn_dp_groups(),
                model.num_attn_shards()
            ),
            (8, 1, 8)
        );
        let layout = SpeculativeUnifiedModel::kv_cache_layout(&model);
        layout.check_placement(8).unwrap();
        layout.validate().unwrap();
        assert_eq!(
            layout.parts[0].per_gpu_bytes_per_entry(),
            68.0 * 256.0 / 8.0
        );
        assert_eq!(layout.parts[1].per_gpu_bytes_per_entry(), 68.0 * 72.0 / 8.0);
        let slots = slot_inputs(&model, &spec_input(1, 7, 16, 262_144, None));
        assert_eq!(
            input_of(&slots, "moe_layers.attn.attn_decode").unwrap()["num_rows"],
            128
        );
        let mega = input_of(&slots, "moe_layers.moe.mega_moe").unwrap();
        assert_eq!(
            (&mega["num_tokens"], &mega["group_tokens"]),
            (&16.into(), &128.into())
        );
        // Decode only.
        assert!(model
            .check_input(&spec_input(1, 7, 1, 8192, Some((4096, 1024))))
            .is_err());
    }

    #[test]
    fn dcp_needs_one_group_and_the_separate_prologue() {
        let (m, d) = (load_target(), load_draft());
        let bridge = PerfApiBridge::structure_only();
        let fused = MinimaxM4Parallel {
            attention_prologue: AttentionPrologue::Fused,
            ..dcp(8, 1)
        };
        for p in [fused, dcp(4, 2), dcp(1, 1)] {
            let r = build("x".into(), &m, &d, p, &demand(&m), &bridge);
            assert!(matches!(r, Err(BuildError::FitFailed { .. })));
        }
        assert!(AttentionPlacement::parse("dcp", "fused", 0.0).is_err());
        assert!(AttentionPlacement::parse("ring", "fused", 1.0).is_err());
        assert_eq!(
            AttentionPlacement::parse("owner", "fused", 0.0).unwrap(),
            AttentionPlacement::RequestOwned
        );
    }

    #[test]
    fn owner_needs_a_projection_group() {
        let m = load_target();
        let d = load_draft();
        let bridge = PerfApiBridge::structure_only();
        let r = build("x".into(), &m, &d, owner(1, 8), &demand(&m), &bridge);
        assert!(matches!(r, Err(BuildError::FitFailed { .. })));
        let rows = MinimaxM4Parallel {
            indexer_split: IndexerSplit::Rows,
            ..owner(8, 1)
        };
        assert!(build("x".into(), &m, &d, rows, &demand(&m), &bridge).is_err());
    }
}

#[cfg(test)]
mod work_map_tests {
    use super::tests::parallel;
    use super::*;
    use std::collections::BTreeSet;

    /// Communication locations, which no necessary-work map lists.
    const COMMUNICATION: [&str; 22] = [
        "_all_reduce",
        "_all_reduce_large",
        ".q_to_owner",
        ".kv_index_all_gather",
        ".q_all_gather",
        ".candidate_all_gather",
        ".partial_all_to_all",
        ".q_to_rows",
        ".new_kv_all_gather",
        ".prefix_broadcast",
        ".tier_read_all_gather",
        ".o_to_heads",
        ".embed_rs",
        ".row_all_gather",
        ".final_ag",
        ".batch_sharded_all_to_all",
        ".batch_sharded_gather",
        ".ag",
        ".rs",
        ".fused_ag",
        ".fused_rs",
        ".indexer_select_ag",
    ];

    fn mapped(file: &str, arch: &str) -> BTreeSet<String> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("model/work/location_maps")
            .join(file);
        let map: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_eq!(map["arch_types"], serde_json::json!([arch]), "{file}");
        map["locations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["location"].as_str().unwrap().to_string())
            // The analyzer goes by kind: the epilogue's collectives are elementwise
            // kernels, which the maps of the TP layouts list.
            .filter(|name| !COMMUNICATION.iter().any(|c| name.ends_with(c)))
            .collect()
    }

    fn compiled(manifest: CostManifest) -> BTreeSet<String> {
        manifest
            .slots
            .into_iter()
            .map(|slot| slot.name)
            .filter(|name| !COMMUNICATION.iter().any(|c| name.ends_with(c)))
            .collect()
    }

    fn unified(p: MinimaxM4Parallel) -> CostManifest {
        let m = super::tests::load_target();
        let d = super::tests::load_draft();
        build(
            "unified".into(),
            &m,
            &d,
            p,
            &super::tests::demand(&m),
            &PerfApiBridge::structure_only(),
        )
        .unwrap()
        .cost_tree()
        .manifest()
    }

    #[test]
    fn necessary_work_maps_cover_the_compiled_locations() {
        for (tag, tp, dp) in [("tp", 8u16, 1u16), ("dp", 1, 8), ("owner", 8, 1)] {
            let arch = format!("minimax_m4_{tag}_attn_ep_moe_dspark");
            for (suffix, draft_tokens) in [("dspark", 7), ("target", 0)] {
                let p = MinimaxM4Parallel {
                    draft_tokens,
                    fused_ag_min_rows: 0,
                    fused_rs_min_rows: 0,
                    ..if tag == "owner" {
                        super::tests::owner(tp, dp)
                    } else {
                        parallel(tp, dp)
                    }
                };
                let actual = compiled(unified(p));
                let map = mapped(
                    &format!("minimax_m4_{tag}_attn_ep_moe_{suffix}.json"),
                    &arch,
                );
                assert_eq!(
                    actual,
                    map,
                    "{arch} k{draft_tokens}: compiled-only {:?}, map-only {:?}",
                    actual.difference(&map).collect::<Vec<_>>(),
                    map.difference(&actual).collect::<Vec<_>>()
                );
            }
        }
        assert_eq!(
            compiled(unified(super::tests::dcp(8, 1))),
            mapped(
                "minimax_m4_owner_attn_ep_moe_dcp_dspark.json",
                "minimax_m4_owner_attn_ep_moe_dspark"
            )
        );
        for (tp, file) in [
            (1, "minimax_m4_cp_prefill_ep_moe_tp1.json"),
            (2, "minimax_m4_cp_prefill_ep_moe.json"),
            (8, "minimax_m4_cp_prefill_ep_moe.json"),
        ] {
            assert_eq!(
                compiled(unified(super::tests::context_parallel(tp))),
                mapped(file, "minimax_m4_cp_prefill_ep_moe"),
                "tp {tp}"
            );
        }
        let m = super::tests::load_target();
        let d = super::tests::load_draft();
        let target = build(
            "pp".into(),
            &m,
            &d,
            MinimaxM4Parallel {
                draft_tokens: 0,
                ..parallel(1, 4)
            },
            &super::tests::demand(&m),
            &PerfApiBridge::structure_only(),
        )
        .unwrap();
        let pipeline = pp::Pipeline::new(target, &m, 2).unwrap();
        let actual: BTreeSet<String> = pipeline
            .stages()
            .iter()
            .flat_map(|s| {
                compiled(crate::arch::contract::IterwiseUnifiedModel::cost_log_manifest(s.as_ref()))
            })
            .collect();
        let map = mapped("minimax_m4_pp.json", "minimax_m4_pp");
        assert_eq!(
            actual,
            map,
            "pp: compiled-only {:?}, map-only {:?}",
            actual.difference(&map).collect::<Vec<_>>(),
            map.difference(&actual).collect::<Vec<_>>()
        );
    }
}

#[cfg(test)]
mod hisparse_tests {
    use std::sync::Arc;

    use super::tests::{build_with, load_target, owner, parallel};
    use super::*;
    use crate::arch::contract::{
        IterwiseUnifiedModel, SpeculativeArchGroupInput, SpeculativeDecodeInput,
    };
    use crate::arch::hisparse::{
        MissTable, MissTableBuffer, DEVICE_BUFFER_PART, HISPARSE_H2D_IO_KIND,
    };

    /// 68 layers x one 256-d FP8 vector.
    const KV_BPT: u64 = 68 * 256;

    fn table(buffers: &[u32], top_k: u32) -> MissTable {
        MissTable {
            source: "unit test".into(),
            top_k,
            widths: vec![1, 8],
            ctx_points: vec![10_000.0, 100_000.0],
            buffers: buffers
                .iter()
                .map(|&buffer_tokens| MissTableBuffer {
                    buffer_tokens,
                    misses_per_layer: vec![vec![160.0, 320.0], vec![800.0, 1600.0]],
                    prefetchable_fraction: vec![vec![0.0, 0.0], vec![0.0, 0.0]],
                })
                .collect(),
        }
    }

    fn config(buffer_tokens: u32) -> HisparseConfig {
        HisparseConfig {
            buffer_tokens,
            gpus_per_node: Some(8),
            miss_table: Some(Arc::new(table(&[4016, 8192], 2048))),
            ..HisparseConfig::default()
        }
    }

    fn offloaded(tp: u16, dp: u16, draft_tokens: u32, buffer_tokens: u32) -> MinimaxM4Model {
        build_with(MinimaxM4Parallel {
            draft_tokens,
            ..parallel(tp, dp)
        })
        .with_hisparse(&load_target(), config(buffer_tokens))
        .unwrap()
    }

    fn owned(tp: u16, dp: u16, table: MissTable) -> MinimaxM4Model {
        build_with(owner(tp, dp))
            .with_hisparse(
                &load_target(),
                HisparseConfig {
                    miss_table: Some(Arc::new(table)),
                    ..config(8192)
                },
            )
            .unwrap()
    }

    fn part<'a>(layout: &'a KvCacheLayout, name: &str) -> Option<&'a KvCachePart> {
        layout.parts.iter().find(|part| part.name == name)
    }

    /// `kv_lens[g]` are group g's decode requests, each verifying `k + 1` rows.
    fn input(k: u32, kv_lens: &[Vec<u32>]) -> SpeculativeArchInput {
        SpeculativeArchInput {
            draft_tokens: k,
            groups: kv_lens
                .iter()
                .map(|lens| SpeculativeArchGroupInput {
                    batch_tokens: (k + 1) * lens.len() as u32,
                    prefill_tokens: 0,
                    decode_tokens: (k + 1) * lens.len() as u32,
                    prefill_chunk_pairs: Vec::new(),
                    decode_requests: lens
                        .iter()
                        .map(|&kv_len| SpeculativeDecodeInput {
                            kv_len,
                            query_len: k + 1,
                            committed_rows: 1,
                        })
                        .collect(),
                    total_kv_len: lens.iter().sum(),
                })
                .collect(),
            tokens_per_source_rank: vec![],
            dsa_cp: Vec::new(),
        }
    }

    /// Catches the shared KV left on the GPU, a buffer charged at another
    /// width or placement than `msa2_kv`, the index keys or the draft window
    /// moved off the GPU, or a host tier sized off one copy under TP.
    #[test]
    fn hisparse_swaps_the_shared_kv_for_a_device_buffer() {
        for tp in [1u16, 8] {
            let plain = build_with(parallel(tp, 1));
            let model = offloaded(tp, 1, 7, 8192);
            let layout = SpeculativeUnifiedModel::kv_cache_layout(&model);
            layout.check_placement(tp).unwrap();
            layout.validate().unwrap();
            assert!(part(&layout, MSA2_KV_PART).is_none());
            let plain_layout = SpeculativeUnifiedModel::kv_cache_layout(&plain);
            for kept in ["msa2_index", "dspark_draft"] {
                assert_eq!(part(&layout, kept), part(&plain_layout, kept), "{kept}");
            }
            let buffer = part(&layout, DEVICE_BUFFER_PART).unwrap();
            assert_eq!(buffer.growth, KvGrowth::PerRequest);
            assert!(!buffer.prefix_reusable);
            assert_eq!(
                buffer.placement,
                part(&plain_layout, MSA2_KV_PART).unwrap().placement
            );
            assert_eq!(buffer.per_gpu_bytes_per_entry(), (8192 * KV_BPT) as f64);
            assert_eq!(
                layout.per_token_bytes(),
                plain_layout.per_token_bytes() - KV_BPT * u64::from(tp)
            );
            let offload = SpeculativeUnifiedModel::kv_host_offload(&model).unwrap();
            assert_eq!(offload.host_bytes_per_token, KV_BPT * u64::from(tp));
            assert_eq!(offload.device_bytes_per_request, buffer.bytes_per_entry);
            assert_eq!(
                offload.host_bytes_per_partition,
                250_000_000_000 * u64::from(tp)
            );
            assert_eq!(offload.prefill_latent_bytes_per_token, 0);
            // A PD receiver takes the hand-off's shared KV into host DRAM.
            assert_eq!(
                part(&model.handoff_receiver_layout(), MSA2_KV_PART),
                part(&plain_layout, MSA2_KV_PART)
            );
        }
    }

    /// Catches the draft window blocking a hand-off no prefill sends it in, the
    /// decode's own accounting changing with it, or the exception widening to
    /// a target part.
    #[test]
    fn a_handoff_takes_the_draft_window_as_state_the_decode_builds() {
        use crate::worker::kv::check_handoff_layouts;
        for (tp, dp) in [(1u16, 8u16), (8, 1), (1, 64)] {
            let model = build_with(parallel(tp, dp));
            let own = SpeculativeUnifiedModel::kv_cache_layout(&model);
            let window = part(&own, "dspark_draft").unwrap();
            assert_eq!(
                window.growth,
                KvGrowth::SlidingWindow {
                    window_tokens: 2_048
                }
            );
            // The prefill caches the target alone.
            let mut sent = own.clone();
            sent.parts.retain(|part| part.model == ModelRole::Target);
            let stages = [sent.clone()];
            let receiver = model.handoff_receiver_layout();
            let check = check_handoff_layouts(&stages, &receiver).unwrap();
            assert_eq!(check.receiver_only_parts, ["dspark_draft"]);
            assert_eq!(check.sent_state_bytes, 0);
            assert_eq!(check.received_state_bytes, 2_048 * 5_120);
            assert!(check_handoff_layouts(&stages, &own).is_err());
            // Every target part must still match.
            for name in [MSA2_KV_PART, "msa2_index"] {
                let mut missing = sent.clone();
                missing.parts.retain(|part| part.name != name);
                assert!(
                    check_handoff_layouts(&[missing], &receiver).is_err(),
                    "{name}"
                );
                let mut resized = sent.clone();
                let part = resized.parts.iter_mut().find(|part| part.name == name);
                part.unwrap().bytes_per_entry *= 2;
                assert!(
                    check_handoff_layouts(&[resized], &receiver).is_err(),
                    "{name}"
                );
            }
        }
    }

    /// Catches the host tier not reaching the worker through either contract
    /// (verify model, target-only face), or a plain model claiming one.
    #[test]
    fn the_offload_reaches_both_worker_contracts() {
        assert!(SpeculativeUnifiedModel::kv_host_offload(&build_with(parallel(1, 8))).is_none());
        let verify = offloaded(1, 8, 7, 8192);
        let target = MinimaxM4TargetModel(offloaded(1, 8, 0, 8192));
        assert_eq!(
            IterwiseUnifiedModel::kv_host_offload(&target),
            SpeculativeUnifiedModel::kv_host_offload(&verify)
        );
        assert!(IterwiseUnifiedModel::kv_host_offload(&target).is_some());
        // The target face also holds the buffer, not the shared KV.
        let layout = IterwiseUnifiedModel::kv_cache_layout(&target);
        assert!(part(&layout, MSA2_KV_PART).is_none());
        assert!(part(&layout, DEVICE_BUFFER_PART).is_some());
    }

    /// Catches a copy leaf missing a DP group (or one per TP rank instead of
    /// per group), landing before a kernel slot, a context the buffer holds
    /// billed, or misses read at another width or bytes per layer-token.
    #[test]
    fn one_io_step_per_attention_dp_group_and_none_inside_the_buffer() {
        for (tp, dp) in [(1u16, 8u16), (8, 2), (8, 1)] {
            let plain = build_with(parallel(tp, dp));
            let model = offloaded(tp, dp, 7, 8192);
            let slots = model.cost_log_manifest().slots;
            let copies: Vec<usize> = slots
                .iter()
                .enumerate()
                .filter(|(_, slot)| slot.kind == HISPARSE_H2D_IO_KIND)
                .map(|(index, _)| index)
                .collect();
            assert_eq!(copies, (plain.n_slots..model.n_slots).collect::<Vec<_>>());
            assert_eq!(copies.len(), usize::from(dp));
            // Group 0: one request inside the buffer, one at 100K; the others idle.
            let mut lens = vec![Vec::new(); usize::from(dp)];
            lens[0] = vec![8192, 100_000];
            let step = model.normalize(&input(7, &lens)).unwrap();
            assert_eq!(step.hisparse.len(), usize::from(dp));
            let g0 = step.hisparse[0];
            assert_eq!((g0.decode_requests, g0.offloaded_requests), (2, 1));
            // Width 8 at 100K from the table.
            assert_eq!(g0.misses_per_layer, 1600.0);
            assert_eq!(g0.io_bytes, 1600.0 * 256.0 * 68.0);
            assert!((g0.exposed_ms - 0.5 * g0.io_bytes / 50e9 * 1e3).abs() < 1e-12);
            for idle in &step.hisparse[1..] {
                assert_eq!(idle.exposed_ms, 0.0);
            }
            let inside = model
                .normalize(&input(7, &vec![vec![8192]; usize::from(dp)]))
                .unwrap();
            assert!(inside.hisparse.iter().all(|s| s.io_bytes == 0.0));
            let (mut s, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
            let with = model.eval_speculative_iter_with_inputs(
                &input(7, &lens),
                &mut s,
                &mut scratch,
                &mut inputs,
            );
            let without = plain.eval_speculative_iter(&input(7, &lens), &mut s, &mut scratch);
            assert!((with.m.time_ms - without.m.time_ms - g0.exposed_ms as f32).abs() < 1e-3);
        }
        // The target-only face reads width 1.
        let target = offloaded(1, 1, 0, 8192);
        let step = target.normalize(&input(0, &[vec![100_000]])).unwrap();
        assert_eq!(step.hisparse[0].misses_per_layer, 320.0);
    }

    /// Catches an owner's buffer or host copy sized by its projection group
    /// instead of the one rank that holds the request.
    #[test]
    fn an_owner_keeps_one_buffer_and_one_host_copy_per_request() {
        for (tp, dp) in [(8u16, 1u16), (4, 2)] {
            let plain = SpeculativeUnifiedModel::kv_cache_layout(&build_with(owner(tp, dp)));
            let model = owned(tp, dp, table(&[8192], 2048));
            let layout = SpeculativeUnifiedModel::kv_cache_layout(&model);
            layout.check_placement(1).unwrap();
            assert!(part(&layout, MSA2_KV_PART).is_none());
            assert_eq!(part(&layout, "msa2_index"), part(&plain, "msa2_index"));
            let buffer = part(&layout, DEVICE_BUFFER_PART).unwrap();
            assert_eq!(buffer.bytes_per_entry, 8192 * KV_BPT);
            let offload = SpeculativeUnifiedModel::kv_host_offload(&model).unwrap();
            assert_eq!(offload.host_bytes_per_token, KV_BPT);
            assert_eq!(offload.device_bytes_per_request, 8192 * KV_BPT);
            assert_eq!(offload.host_bytes_per_partition, 250_000_000_000);
        }
    }

    /// Catches one copy billed for a whole projection group, ranks' copies
    /// summed instead of maxed, or a request billed to a rank not owning it.
    #[test]
    fn an_owner_step_waits_for_the_rank_with_the_most_misses() {
        for (tp, dp) in [(8u16, 1u16), (4, 2)] {
            let (plain, model) = (
                build_with(owner(tp, dp)),
                owned(tp, dp, table(&[8192], 2048)),
            );
            assert_eq!(model.n_slots, plain.n_slots + 8);
            // Rank 2 owns one missing request, rank 5 two; the rest hit or idle.
            let mut lens = vec![vec![8192]; 8];
            lens[0].clear();
            lens[2] = vec![100_000];
            lens[5] = vec![100_000, 8192, 100_000];
            let step = model.normalize(&input(7, &lens)).unwrap();
            let misses: Vec<f64> = step.hisparse.iter().map(|s| s.misses_per_layer).collect();
            assert_eq!(misses, [0.0, 0.0, 1600.0, 0.0, 0.0, 3200.0, 0.0, 0.0]);
            let (mut s, mut scratch) = (Vec::new(), Vec::new());
            let mut time = |m: &MinimaxM4Model| {
                m.eval_speculative_iter(&input(7, &lens), &mut s, &mut scratch)
                    .m
                    .time_ms
            };
            let slowest = step.hisparse[5].exposed_ms as f32;
            assert!(slowest > 0.0);
            assert!((time(&model) - time(&plain) - slowest).abs() < 1e-3);
        }
    }

    /// Catches HiSparse changing an owner step by anything but its copy.
    #[test]
    fn an_owner_step_without_misses_is_the_plain_step() {
        let mut none = table(&[8192], 2048);
        none.buffers[0].misses_per_layer = vec![vec![0.0; 2]; 2];
        let (plain, model) = (build_with(owner(8, 1)), owned(8, 1, none));
        let batch = input(7, &vec![vec![100_000, 50_000]; 8]);
        let (mut a, mut b, mut scratch) = (Vec::new(), Vec::new(), Vec::new());
        let with = model.eval_speculative_iter(&batch, &mut a, &mut scratch);
        let without = plain.eval_speculative_iter(&batch, &mut b, &mut scratch);
        assert_eq!(with.m.time_ms, without.m.time_ms);
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.m.time_ms, y.m.time_ms);
        }
    }

    /// Catches a buffer that is not a whole number of 16-token blocks, or a
    /// top-k not derived from the model's block selection.
    #[test]
    fn the_buffer_rounds_up_to_whole_blocks() {
        let model = offloaded(1, 8, 7, 4001);
        let h = model.hisparse.as_ref().unwrap();
        assert_eq!(h.config.buffer_tokens, 4016);
        assert_eq!(h.config.top_k, 128 * 16);
        assert_eq!(
            part(&model.kv_cache_layout, DEVICE_BUFFER_PART)
                .unwrap()
                .bytes_per_entry,
            4016 * KV_BPT
        );
        assert_eq!(
            offloaded(1, 8, 7, 8192)
                .hisparse
                .unwrap()
                .config
                .buffer_tokens,
            8192
        );
    }

    /// Catches M4 falling back to the GLM analytic curve or kernel model, a
    /// node DRAM split with no GPU count, or a table replayed at another
    /// top-k or buffer.
    #[test]
    fn m4_rejects_what_it_cannot_price() {
        let m = load_target();
        let reject = |c: HisparseConfig| {
            build_with(parallel(1, 8))
                .with_hisparse(&m, c)
                .err()
                .map(|e| e.to_string())
                .expect("must be rejected")
        };
        let no_table = reject(HisparseConfig {
            miss_table: None,
            ..config(8192)
        });
        assert!(no_table.contains("hisparse_miss_table"), "{no_table}");
        let no_gpus = reject(HisparseConfig {
            gpus_per_node: None,
            ..config(8192)
        });
        assert!(no_gpus.contains("hisparse_gpus_per_node"), "{no_gpus}");
        let dcp = build_with(MinimaxM4Parallel {
            attention: AttentionPlacement::DecodeContextParallel {
                exchange: DcpExchange::parse("none", 0.0).unwrap(),
            },
            attention_prologue: AttentionPrologue::Separate,
            ..owner(8, 1)
        })
        .with_hisparse(&m, config(8192))
        .err()
        .expect("must be rejected")
        .to_string();
        assert!(dcp.contains("request-owned"), "{dcp}");
        let kernel = reject(HisparseConfig {
            kernel_model: Some(crate::arch::hisparse::KernelModel {
                source: "glm".into(),
                anchors: 21.0,
                anchor_const_us: 0.0,
                anchor_per_request_us: 0.0,
                anchor_per_miss_row_us: 0.0,
                follower_alpha_us: 0.0,
                follower_knee: 0.0,
            }),
            ..config(8192)
        });
        assert!(kernel.contains("hisparse_kernel_model"), "{kernel}");
        reject(HisparseConfig {
            miss_table: Some(Arc::new(table(&[8192], 1024))),
            ..config(8192)
        });
        // 4001 rounds to 4016, which this table lacks.
        reject(HisparseConfig {
            miss_table: Some(Arc::new(table(&[4001], 2048))),
            ..config(4001)
        });
    }

    /// Catches the selector params not reaching the config, or the GLM
    /// reader picking up an M4 tag.
    #[test]
    fn the_m4_tags_parse_their_hisparse_params() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m4_miss.json");
        std::fs::write(
            &path,
            serde_json::json!({
                "source": "unit test", "top_k": 2048, "widths": [1, 8],
                "ctx_points": [10000.0, 100000.0],
                "buffers": [{"buffer_tokens": 8192,
                    "misses_per_layer": [[160.0, 320.0], [800.0, 1600.0]],
                    "prefetchable_fraction": [[0.0, 0.0], [0.0, 0.0]]}]
            })
            .to_string(),
        )
        .unwrap();
        for tag in [
            "minimax_m4_dp_attn_ep_moe_dspark",
            "minimax_m4_tp_attn_ep_moe_dspark",
            "minimax_m4_owner_attn_ep_moe_dspark",
        ] {
            let sel: crate::arch::config::IterArchSel = serde_json::from_value(serde_json::json!({
                "type": tag,
                "model_config": "model/config/minimax_m4.json",
                "fp8": true,
                "hisparse_buffer_tokens": 8192,
                "hisparse_gpus_per_node": 8,
                "hisparse_h2d_gb_per_s": 64.0,
                "hisparse_exposed_io_fraction": 1.0,
                "hisparse_miss_table": path.to_string_lossy(),
                "hisparse_prefill": "load_once",
            }))
            .unwrap();
            assert_eq!(sel.hisparse(), Ok(None));
            let c = sel.minimax_m4_hisparse().unwrap().unwrap();
            assert_eq!(c.buffer_tokens, 8192);
            assert_eq!(c.gpus_per_node, Some(8));
            assert_eq!(c.h2d_gb_per_s, 64.0);
            assert_eq!(c.exposed_io_fraction, 1.0);
            assert_eq!(c.prefill, crate::arch::hisparse::HisparsePrefill::LoadOnce);
            assert!(c.miss_table.is_some());
            let plain: crate::arch::config::IterArchSel =
                serde_json::from_value(serde_json::json!({
                    "type": tag,
                    "model_config": "model/config/minimax_m4.json",
                    "fp8": true,
                }))
                .unwrap();
            assert_eq!(plain.minimax_m4_hisparse(), Ok(None));
        }
    }
}
