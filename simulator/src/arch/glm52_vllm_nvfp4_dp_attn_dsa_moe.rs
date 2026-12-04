//! GLM-5.2/5.3 NVIDIA NVFP4 under data-parallel attention and expert-parallel
//! MoE, aligned to vLLM on B200 (`--data-parallel-size N
//! --enable-expert-parallel`, tensor parallel 1).
//!
//! GLM-5.3 NVFP4 is the same graph, so one arch covers both checkpoints.
//!
//! Every GPU is its own vLLM engine: it schedules its own batch and owns the
//! KV of the requests it admitted, so the iteration has `ep_size` attention
//! groups and a token's cache lives on exactly one GPU. Attention, the dense
//! FFN, the shared expert, the embedding and the full-vocabulary lm_head run at
//! TP1 -- all 64 heads, no all-reduce -- on each GPU's own tokens. Their
//! leaves come from the TP/EP graph's EP1 recipe (`glm52_vllm_nvfp4_dsa_moe.rs`)
//! and keep its names, so the GLM-5.2 kernel labels apply.
//!
//! Only the routed experts are sharded. Under DP plus EP vLLM selects the
//! modular TRTLLM NVFP4 experts (the monolithic kernel declines an all-to-all
//! parallel config) behind the naive DP/EP prepare-finalize, so a sparse layer
//! runs, per GPU:
//!
//! 1. the post-attention residual RMSNorm, the router GEMM and the bias top-k
//!    select on the GPU's own tokens (the router-select leaf exists only here);
//! 2. the shared expert, inline above 256 local tokens and on an auxiliary
//!    stream at or below it, where it overlaps everything up to the combine;
//! 3. NVFP4 quantization of the local tokens with the static scale;
//! 4. one grouped all-gatherv of the packed activations, block scales, top-k
//!    weights and top-k IDs (`moe_ep_quantized_all_gather`);
//! 5. the precomputed-routing fused MoE over every gathered token, on this
//!    GPU's 256 / ep_size experts (`flashinfer_trtllm_routed_sm100`);
//! 6. the bf16 reduce-scatterv back to each GPU's own tokens
//!    (`moe_ep_reduce_scatter`).
//!
//! The ranks synchronize only at the gather and the scatter, so the work
//! between two collectives is billed as the slowest rank's whole segment: a
//! sparse layer's attention, router, serial shared expert and quantization are
//! one `Max` over ranks of their sum. Dense layers, the embedding and the
//! output head are `Max` over ranks per section, which is exact when the
//! ranks carry similar batches and an upper bound otherwise.
//!
//! A rank with nothing scheduled runs vLLM's one-token dummy batch to join the
//! collectives. The ranks then agree on a step size
//! (`vllm/v1/worker/dp_utils.py` `_synchronize_dp_ranks`): when the busiest
//! rank's count fits a captured CUDA graph, every rank, the dummy ones
//! included, pads to that graph's size, so the gather carries `ep_size` times
//! the padded count; when it does not, the step runs eager and the
//! collectives see the real per-rank counts, with one token from each idle
//! rank. Under padding every kernel outside the attention graph break runs on
//! the padded rows; attention and the lm_head (on the sampled rows only) keep
//! the real counts. With no capture sizes every step is eager, and an idle
//! rank's compute is billed as zero (it hides under the busy ranks' `Max`).
//!
//! # Options
//!
//! - **DFlash2 verify target** (`glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2`,
//!   built through [`build_verify_configs`]): each decode request presents
//!   `draft_tokens + 1` rows at its final KV length, the DSA indexer scores
//!   them as one `next_n` group, the lm_head scores every one, and the routed
//!   experts see the request's rows as one verify block. Padding and the dummy
//!   batch are unchanged: they count tokens, and an idle rank's
//!   `execute_dummy_batch` still schedules one.
//! - **SGLang HiSparse** ([`Glm52VllmNvfp4DpAttnDsaMoeModel::with_hisparse`],
//!   `arch::hisparse`, a rough analytic model): the per-token GPU cache
//!   shrinks to the indexer keys, a fixed latent buffer per request and a host
//!   tier join the capacity contract (`kv_host_offload`), and each step adds
//!   the exposed host -> device miss copy as one more `Max` over ranks.
//! - **`expert_exchange: mega_moe`** (the GLM-5.3-Flash DP arch's option, same
//!   semantics): DeepGEMM's `nvfp4_mega_moe` (vLLM's `MEGA_MOE_NVFP4` experts)
//!   runs the dispatch, the routed experts, the combine and the checkpoint's
//!   bf16 shared expert in one launch per rank, priced at the busiest rank's
//!   entered rows, the group's routed tokens and the least-loaded rank's
//!   entered rows. No shared expert runs outside it, on either stream; the
//!   router and its top-k select stay rank-local, and the input staging
//!   (`prepare_megamoe_nvfp4_inputs`) is priced as the NVFP4 input quant. An
//!   engine loads one weight layout at startup, so it is a deployment choice,
//!   never a per-shape best-of. A what-if: vLLM runs GLM mega MoE only in
//!   MXFP8.
//! - **`expert_exchange: fixed_pattern`** (the Flash DP arch's option): the
//!   NVFP4 dispatch and bf16 combine on the fixed-pattern MNNVL exchange
//!   (`op::comm::fixed_exchange`, `mnnvl_lamport` rows at the EP size) in
//!   place of vLLM's pynccl all-gatherv / reduce-scatterv; same slots, the
//!   dispatch quant still its own launch, the shared expert as vLLM runs it.
//! - **DSA context parallelism** (`dsa_context_parallel`, the GLM-5.3-Flash
//!   DP arch's option, same semantics): a long prefill chunk's attention runs
//!   in contiguous segments over every rank
//!   ([`UnifiedArchInput::dsa_cp`]). Every one of the 78 layers is a DSA
//!   layer, so each gets a second, context-parallel shape beside the
//!   rank-local one: the owner's hidden-row scatter, every rank's attention on
//!   its own requests and segments, the all-gathers of the segments' new MLA
//!   latent (576 B) and, on the 21 full-index layers, index key (132 B per
//!   token), and the output gather back to the owner, then the rank's router
//!   / shared expert / FFN on its own rows (`op::comm::dsa_cp_exchange`).
//!   Once per step each owner broadcasts the prefix cache its peers do not
//!   hold. Exactly one shape is non-zero per step. Under
//!   `layer_context_parallel` (worker `dsa_cp_scope: layer`) a chunk's
//!   segments are rows of their ranks in every sublayer (embedding, router,
//!   experts), its logits row stays with the owner, and there is no hidden
//!   scatter or output gather. A peer holds the request's whole cache (every
//!   layer is DSA) while the chunk runs.
//! - **Sequence-sharded indexer** (`indexer_shard_min_context`, a what-if): a
//!   prefill chunk whose context before it is at least the threshold and at
//!   least 7x its append keeps its index keys sharded over the 8 ranks (each
//!   holds 1/8 of the context's keys). On each of the 21 full-index layers
//!   the owner's indexer projections run as before, every rank scores every
//!   sharded query against its shard (gather / logits / top-k on
//!   `(append, context/8)`), the owner merges the ranks' 2,048 candidates
//!   (a top-k over 16,384), and two collectives per layer carry the indexer
//!   queries out (4,224 B per row) and the candidates back (16 KB per row),
//!   priced as fixed-pattern row all-gathers of 8 KB rows. The latent, the
//!   sparse MLA and every other sublayer stay with the owner; decode and the
//!   KV layout are unchanged (the sharded keys' capacity is not
//!   redistributed).
//! - **`dsa_topk_decode`**: the DSA decode top-k as the fastest of
//!   the listed `dsa_persistent_topk_decode` backends at each shape (the
//!   GLM-5.3-Flash ladder's `[deep_select, vllm_cuda]`). The default is vLLM's
//!   `persistent_topk` alone.

use std::sync::Arc;

use crate::arch::contract::{
    DsaCpChunk, DsaCpFacts, DsaCpScope, IterwiseUnifiedModel, KvHostOffload, UnifiedArchInput,
};
use crate::arch::glm52_model_cfg::{Glm52ModelCfg, Glm52MtpMode};
use crate::arch::glm52_vllm_nvfp4_dsa_moe::{
    self as ep_graph, attention_input, build_atomic, eval_atomic_or_zero, kv_cache_layout,
    normalize_group, Glm52VllmNvfp4DsaMoeConfigs, Glm52VllmNvfp4DsaMoeParallel,
    Glm52VllmNvfp4DsaMoeResolved, NormalizedGroup, CHECKPOINT_MAX_CONTEXT, NUM_DENSE_LAYERS,
    NUM_INITIAL_SHARED_LAYERS,
};
use crate::arch::glm52_vllm_nvfp4_pp_dsa_moe::eval_compiled;
use crate::arch::glm53_flash_vllm_fp8_dp_attn_ep_moe::ExpertExchange;
use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::graph_padded_tokens;
use crate::arch::hisparse::{push_rank_step, HisparseConfig, HisparseRankStep};
use crate::arch::kv_layout::{KvCacheLayout, KvCachePart};
use crate::op::comm::{
    DsaCpExchangeConfig, DsaCpLayerExchange, DsaCpPrefixBroadcast, DsaCpTraffic,
    FixedExpertExchangeConfig,
};
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelInput, MegaMoeKernel, MegaMoeKernelConfig,
    MegaMoeKernelInput, MoeEpCollectiveKernelInput, MoeEpQuantizedAllGatherKernel,
    MoeEpQuantizedAllGatherKernelConfig, MoeEpReduceScatterKernel, MoeEpReduceScatterKernelConfig,
    Nvfp4FusedMoeKernel, Nvfp4FusedMoeKernelInput, Nvfp4QuantKernel, Nvfp4QuantKernelInput,
    ResidualRmsNormKernel, ResidualRmsNormKernelInput, RowAllGatherKernel,
    RowAllGatherKernelConfig, SingleGemmKernel, SingleGemmKernelInput,
};
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, SlotInput,
};
use crate::worklet::VllmGlm52DsaAttnLocalWorkletInput;
use crate::worklet::{
    Glm52DenseFfnLocalWorklet, Glm52DenseFfnLocalWorkletInput, Glm52MoeRouterLocalWorklet,
    Glm52MoeRouterLocalWorkletInput, Glm52SharedExpertLocalWorklet,
    Glm52SharedExpertLocalWorkletInput, Nvfp4MoeLocalWorklet, Nvfp4MoeLocalWorkletConfig,
    Nvfp4MoeLocalWorkletResolved, VllmGlm52DsaAttnLocalWorklet,
    VllmGlm52DsaAttnLocalWorkletResolved,
};

const ARCH_KIND: &str = "glm52_vllm_nvfp4_dp_attn_dsa_moe";
const NUM_SPARSE_CYCLES: u32 = 18;
const NUM_SHARED_PER_CYCLE: u32 = 3;
/// vLLM's `VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD`: at or below this many
/// local tokens the shared expert runs on an auxiliary stream.
const SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD: u32 = 256;
/// One engine's scheduler budget (vLLM's default `max_num_batched_tokens`).
/// It bounds the collective grids at `ep_size` times this many gathered
/// tokens; a larger budget extrapolates past the grid.
const MAX_RANK_BATCH_TOKENS: u32 = 8_192;
const COLLECTIVE_BACKENDS: &[&str] = &["vllm_pynccl"];
const ROUTED_MOE_BACKENDS: &[&str] = &["flashinfer_trtllm_routed_sm100"];
/// vLLM's DeepGEMM `nvfp4_mega_moe` (`expert_exchange: mega_moe`).
const MEGA_MOE_BACKENDS: &[&str] = &["deepgemm_nvfp4_sm100"];
/// Most rows one owner's context-parallel chunks carry in a step: the top of
/// the hidden scatter / output gather grids (the all-gathers run to `ranks`
/// times it). A prefill DP rank schedules chunks up to 32,768 tokens.
const DSA_CP_MAX_CHUNK_TOKENS: u32 = 32_768;
/// One MLA latent row (576 B of FP8 latent + rope) as bf16 values.
const DSA_CP_LATENT_ROW_VALUES: u32 = 288;
/// One 132 B index key (128 FP8 + an FP32 scale) padded to the profiled
/// 144 B bf16 row, one per token.
const DSA_CP_INDEXER_ROW_VALUES: u32 = 72;
/// The sharded indexer's exchange rows: 8 KB as bf16 values (the profiled
/// fixed-pattern row width).
const INDEXER_SHARD_ROW_VALUES: u32 = 4_096;
/// Indexer query row out: 32 heads x 128 FP8 + 32 FP32 weights = 4,224 B.
const INDEXER_SHARD_QUERY_BYTES: u32 = 4_224;
/// Bytes per returned candidate: int32 index + fp32 score.
const INDEXER_SHARD_CANDIDATE_BYTES: u32 = 8;
/// The 21 full-index layers: the 3 dense ones and one per sparse cycle.
const NUM_FULL_INDEX_LAYERS: u32 = NUM_DENSE_LAYERS + NUM_SPARSE_CYCLES;

/// The DSA decode top-k choice (`dsa_topk_decode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DsaTopkDecode {
    /// vLLM's `persistent_topk`.
    #[default]
    VllmCuda,
    /// The faster of DeepSelect and `persistent_topk` at each shape.
    BestOfDeepSelect,
    /// `persistent_topk` priced on `uniform_measured` logits (seeded draws
    /// from a measured live-indexer score CDF) instead of the `uniform`
    /// linspace template, whose run lengths fall off cliffs at some context
    /// lengths for both kernels (B200 2026-12-01: 100k rows 3-4x slower,
    /// 64k/128k fast).
    VllmCudaMeasured,
    /// The faster of DeepSelect and `persistent_topk`, both on
    /// `uniform_measured` logits.
    BestOfDeepSelectMeasured,
}

/// The `dsa_topk_decode` choices the launcher schema advertises.
pub const DSA_TOPK_DECODES: [&str; 4] =
    ["vllm_cuda", "best_of_deep_select", "vllm_cuda_measured", "best_of_deep_select_measured"];

impl DsaTopkDecode {
    /// The `dsa_persistent_topk_decode` backends this choice prices from.
    pub fn backends(self) -> Vec<&'static str> {
        match self {
            Self::VllmCuda | Self::VllmCudaMeasured => vec!["vllm_cuda"],
            Self::BestOfDeepSelect | Self::BestOfDeepSelectMeasured => {
                vec!["deep_select", "vllm_cuda"]
            }
        }
    }

    /// The top-k's `context_mode` override; `None` keeps the indexer's.
    pub fn context_mode(self) -> Option<&'static str> {
        match self {
            Self::VllmCuda | Self::BestOfDeepSelect => None,
            Self::VllmCudaMeasured | Self::BestOfDeepSelectMeasured => Some("uniform_measured"),
        }
    }
}

fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

#[derive(Clone, Debug)]
pub struct Glm52VllmNvfp4DpAttnParallel {
    /// Data-parallel attention ranks, which are also the expert-parallel group.
    pub ep_size: u16,
    pub nvl_num_gpu: u16,
    pub max_model_len: u32,
    pub gpu_name: String,
    /// vLLM's CUDA-graph capture sizes, ascending and deduplicated. Empty:
    /// every step runs eager.
    pub cudagraph_capture_sizes: Vec<u32>,
    /// `MeasuredAllgather` (vLLM's layout), `FixedPattern` or `MegaMoe`
    /// (module doc).
    pub expert_exchange: ExpertExchange,
    /// DSA decode top-k (module doc).
    pub dsa_topk_decode: DsaTopkDecode,
    /// Compile the DSA context-parallel shape (module doc). Off compiles
    /// nothing new.
    pub dsa_context_parallel: bool,
    /// Also price whole-layer context-parallel chunks
    /// ([`DsaCpScope::Layer`]). Needs `dsa_context_parallel`; compiles nothing
    /// new.
    pub layer_context_parallel: bool,
    /// Sequence-sharded indexer (module doc): the least context before a
    /// prefill chunk whose indexer is sharded. `None`: off.
    pub indexer_shard_min_context: Option<u32>,
    /// Candidates each rank returns per sharded query: 2,048 (the exact
    /// merge, the default) or fewer (an approximation: the merged top-2,048
    /// can differ when one shard holds more than this many of the true top).
    pub indexer_shard_candidates: u32,
}

/// The EP1 recipe every GPU's non-expert work builds from, plus the expert
/// shards and the two collectives around them.
#[derive(Clone, Debug)]
pub struct Glm52VllmNvfp4DpAttnConfigs {
    pub parallel: Glm52VllmNvfp4DpAttnParallel,
    /// TP1 attention, dense FFN, shared expert, router (with its top-k select)
    /// and full-vocabulary head. Its own `nvfp4_moe` is empty: the routed
    /// experts are [`Self::routed_experts`].
    pub local: Glm52VllmNvfp4DsaMoeConfigs,
    /// One identity-free active-count-ranked workload per EP rank, on the
    /// precomputed-routing backend.
    pub routed_experts: Vec<Nvfp4MoeLocalWorkletConfig>,
    pub dispatch: MoeEpQuantizedAllGatherKernelConfig,
    pub combine: MoeEpReduceScatterKernelConfig,
    /// `Some` under `expert_exchange: mega_moe`, in place of `dispatch`, the
    /// routed experts, `combine` and the shared expert.
    pub mega_moe: Option<MegaMoeKernelConfig>,
    /// `Some` under `dsa_context_parallel`.
    pub dsa_cp: Option<DsaCpExchangeConfig>,
    /// The sharded indexer's query and candidate exchange (one 8 KB-row
    /// all-gather config); `Some` under `indexer_shard_min_context`.
    pub indexer_shard: Option<RowAllGatherKernelConfig>,
}

#[derive(Clone, Debug)]
pub struct Glm52VllmNvfp4DpAttnResolved {
    pub parallel: Glm52VllmNvfp4DpAttnParallel,
    pub local: Glm52VllmNvfp4DsaMoeResolved,
    pub routed_experts: Vec<Nvfp4MoeLocalWorkletResolved>,
    pub dispatch: MoeEpQuantizedAllGatherKernelConfig,
    pub combine: MoeEpReduceScatterKernelConfig,
    pub mega_moe: Option<MegaMoeKernelConfig>,
    pub dsa_cp: Option<DsaCpExchangeConfig>,
    pub indexer_shard: Option<RowAllGatherKernelConfig>,
}

/// `body_demand` is the whole body's routed demand, folded over `ep_size`
/// ranks as the TP/EP graph folds it.
pub fn build_configs(
    model: &Glm52ModelCfg,
    parallel: &Glm52VllmNvfp4DpAttnParallel,
    body_demand: &ExpertDemand,
    fp8: bool,
) -> Result<Glm52VllmNvfp4DpAttnConfigs, BuildError> {
    build_configs_for(model, parallel, body_demand, fp8, None)
}

/// The target of a speculative deployment whose proposer is a separate
/// checkpoint (GLM-5.3's DFlash2): every rank verifies `draft_tokens + 1` rows
/// per decode request, through the TP/EP graph's
/// [`build_verify_configs`](ep_graph::build_verify_configs) recipe at TP1.
/// `body_demand` must group the verify width's rows.
pub fn build_verify_configs(
    model: &Glm52ModelCfg,
    parallel: &Glm52VllmNvfp4DpAttnParallel,
    body_demand: &ExpertDemand,
    fp8: bool,
    draft_tokens: u32,
) -> Result<Glm52VllmNvfp4DpAttnConfigs, BuildError> {
    build_configs_for(model, parallel, body_demand, fp8, Some(draft_tokens))
}

fn build_configs_for(
    model: &Glm52ModelCfg,
    parallel: &Glm52VllmNvfp4DpAttnParallel,
    body_demand: &ExpertDemand,
    fp8: bool,
    draft_tokens: Option<u32>,
) -> Result<Glm52VllmNvfp4DpAttnConfigs, BuildError> {
    // The two collective kernels are measured on 2, 4 and 8 GPUs of one node.
    if !matches!(parallel.ep_size, 2 | 4 | 8) {
        return Err(fit_failed(format!(
            "ep_size {} must be 2, 4 or 8: data-parallel attention needs more than one \
             rank, and the dispatch and combine collectives span one NVLink node",
            parallel.ep_size
        )));
    }
    if parallel.nvl_num_gpu != parallel.ep_size {
        return Err(fit_failed(format!(
            "nvl_num_gpu {} must equal ep_size {}: the group is one NVLink node",
            parallel.nvl_num_gpu, parallel.ep_size
        )));
    }
    if !(1..=CHECKPOINT_MAX_CONTEXT).contains(&parallel.max_model_len) {
        return Err(fit_failed(format!(
            "max_model_len {} must be in 1..={CHECKPOINT_MAX_CONTEXT}",
            parallel.max_model_len
        )));
    }
    if parallel.layer_context_parallel && !parallel.dsa_context_parallel {
        return Err(fit_failed(
            "layer_context_parallel extends the DSA context-parallel shape: it needs \
             dsa_context_parallel",
        ));
    }
    let sizes = &parallel.cudagraph_capture_sizes;
    if sizes.first() == Some(&0) || sizes.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(fit_failed(format!(
            "cudagraph_capture_sizes {sizes:?} must be positive, ascending and distinct"
        )));
    }
    let mega = match parallel.expert_exchange {
        ExpertExchange::MeasuredAllgather => false,
        ExpertExchange::MegaMoe if fp8 => {
            return Err(fit_failed(
                "the mega MoE exchange runs DeepGEMM's nvfp4_mega_moe: it needs the NVFP4 \
                 checkpoint",
            ))
        }
        ExpertExchange::MegaMoe => true,
        ExpertExchange::FixedPattern => false,
    };
    let rank = Glm52VllmNvfp4DsaMoeParallel {
        ep_size: 1,
        nvl_num_gpu: 1,
        max_model_len: parallel.max_model_len,
        gpu_name: parallel.gpu_name.clone(),
    };
    let mut local = match draft_tokens {
        None => ep_graph::build_configs(model, &rank, body_demand, None, fp8, Glm52MtpMode::Off)?,
        Some(draft_tokens) => {
            ep_graph::build_verify_configs(model, &rank, body_demand, fp8, draft_tokens)?
        }
    };
    for attention in [
        &mut local.dense_full_index_attention,
        &mut local.initial_shared_attention,
        &mut local.cycle_full_attention,
        &mut local.cycle_shared_attention,
    ] {
        attention.index_decode_topk_backends = parallel.dsa_topk_decode.backends();
        attention.index_decode_topk_context_mode =
            parallel.dsa_topk_decode.context_mode().map(str::to_string);
    }
    // The modular experts take routing already chosen, so the router runs
    // vLLM's bias top-k on each GPU's own tokens before dispatch.
    local.sparse_router.include_router_select = true;
    let template = local
        .nvfp4_moe
        .first()
        .cloned()
        .ok_or_else(|| fit_failed("the EP1 recipe has no routed-expert config"))?;
    local.nvfp4_moe = Vec::new();
    let routed_experts = Nvfp4MoeLocalWorkletConfig::split_for_ep(
        Nvfp4MoeLocalWorkletConfig {
            ep_size: parallel.ep_size,
            moe_backends: ROUTED_MOE_BACKENDS.to_vec(),
            ..template
        },
        body_demand.clone(),
    );
    let max_total_tokens = MAX_RANK_BATCH_TOKENS
        .checked_mul(u32::from(parallel.ep_size))
        .ok_or_else(|| fit_failed("gathered token bound overflows u32"))?;
    let fixed = (parallel.expert_exchange == ExpertExchange::FixedPattern).then(|| {
        FixedExpertExchangeConfig::new(
            &parallel.gpu_name,
            u32::from(parallel.ep_size),
            model.hidden_dim.get(),
            model.router_top_k.into(),
            max_total_tokens,
        )
    });
    let dispatch = MoeEpQuantizedAllGatherKernelConfig {
        backends: COLLECTIVE_BACKENDS.to_vec(),
        gpu_name: parallel.gpu_name.clone(),
        num_gpus: u32::from(parallel.ep_size),
        hidden_size: model.hidden_dim.clone(),
        top_k: model.router_top_k.into(),
        activation_dtype: DType::Nvfp4E2m1,
        fabric: "nvlink".to_string(),
        max_total_tokens,
        extra_total_tokens: Vec::new(),
    };
    let combine = MoeEpReduceScatterKernelConfig {
        backends: COLLECTIVE_BACKENDS.to_vec(),
        gpu_name: parallel.gpu_name.clone(),
        num_gpus: u32::from(parallel.ep_size),
        hidden_size: model.hidden_dim.clone(),
        dtype: DType::Bf16,
        fabric: "nvlink".to_string(),
        max_total_tokens,
        extra_total_tokens: Vec::new(),
    };
    let mega_moe = mega.then(|| MegaMoeKernelConfig {
        backends: MEGA_MOE_BACKENDS.to_vec(),
        gpu_name: parallel.gpu_name.clone(),
        ep_size: u32::from(parallel.ep_size),
        hidden_size: model.hidden_dim.clone(),
        intermediate_size: model.moe_intermediate_dim.clone(),
        num_experts: model.num_experts.get(),
        num_shared_experts: model.num_shared_experts,
        top_k: model.router_top_k.into(),
        // vLLM MEGA_MOE_NVFP4: per-token NVFP4 dispatch, NVFP4 routed
        // weights, the checkpoint's bf16 shared expert (routed_experts_only)
        // fused.
        activation_dtype: DType::Nvfp4E2m1,
        weight_dtype: DType::Nvfp4E2m1,
        shared_dtype: DType::Bf16,
        max_tokens_per_rank: MAX_RANK_BATCH_TOKENS,
        // The body's demand folded at the group total, as the routed experts
        // of the measured exchange see it; no redundant slots.
        expert_demand: body_demand.clone(),
        placement: SlotPlacement::Contiguous,
        skew_demand: None,
    });
    // The fixed-pattern exchange keeps the measured exchange's slots and
    // shapes on its own (`mnnvl_lamport`) rows.
    let (dispatch, combine) = match fixed {
        Some(fixed) => (fixed.dispatch, fixed.combine),
        None => (dispatch, combine),
    };
    let dsa_cp = parallel.dsa_context_parallel.then(|| {
        DsaCpExchangeConfig::with_rows(
            &parallel.gpu_name,
            u32::from(parallel.ep_size),
            model.hidden_dim.get(),
            DSA_CP_MAX_CHUNK_TOKENS,
            DSA_CP_LATENT_ROW_VALUES,
            DSA_CP_INDEXER_ROW_VALUES,
            1,
        )
    });
    let indexer_shard = parallel
        .indexer_shard_min_context
        .map(|_| RowAllGatherKernelConfig {
            backends: vec!["mnnvl_lamport", "mnnvl_pull"],
            gpu_name: parallel.gpu_name.clone(),
            num_gpus: u32::from(parallel.ep_size),
            hidden_size: INDEXER_SHARD_ROW_VALUES.into(),
            dtype: DType::Bf16,
            fabric: "nvlink".into(),
            max_total_tokens: u32::from(parallel.ep_size) * 8_192,
        });
    Ok(Glm52VllmNvfp4DpAttnConfigs {
        parallel: parallel.clone(),
        local,
        routed_experts,
        dispatch,
        combine,
        mega_moe,
        dsa_cp,
        indexer_shard,
    })
}

pub fn resolve_configs(cfgs: &Glm52VllmNvfp4DpAttnConfigs) -> Glm52VllmNvfp4DpAttnResolved {
    Glm52VllmNvfp4DpAttnResolved {
        parallel: cfgs.parallel.clone(),
        local: ep_graph::resolve_configs(&cfgs.local),
        routed_experts: cfgs
            .routed_experts
            .iter()
            .map(Nvfp4MoeLocalWorklet::resolve_config)
            .collect(),
        dispatch: cfgs.dispatch.clone(),
        combine: cfgs.combine.clone(),
        mega_moe: cfgs.mega_moe.clone(),
        dsa_cp: cfgs.dsa_cp.clone(),
        indexer_shard: cfgs.indexer_shard.clone(),
    }
}

/// One sparse decoder layer under DP attention and EP MoE.
struct DpSparseLayer {
    name: String,
    /// DP ranks, which are the EP ranks.
    ranks: usize,
    attention: VllmGlm52DsaAttnLocalWorklet,
    router: Glm52MoeRouterLocalWorklet,
    shared_expert: Glm52SharedExpertLocalWorklet,
    input_quant: Op<Nvfp4QuantKernel>,
    experts: ExpertPath,
    /// The layer's context-parallel collectives; `Some` under
    /// `dsa_context_parallel`.
    cp: Option<DsaCpLayerExchange>,
    /// The sharded indexer's exchange on a full-index layer.
    shard: Option<IndexerShardExchange>,
}

/// The sharded indexer's two collectives on one full-index layer.
struct IndexerShardExchange {
    queries: Op<RowAllGatherKernel>,
    candidates: Op<RowAllGatherKernel>,
    /// Candidates each rank returns per sharded query.
    per_rank: u32,
}

impl IndexerShardExchange {
    fn build(
        name: &str,
        config: &RowAllGatherKernelConfig,
        per_rank: u32,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let op = |leaf: &str| {
            build_atomic(
                format!("{name}.indexer_shard_{leaf}"),
                config.clone(),
                RowAllGatherKernel::build,
                bridge,
            )
        };
        Ok(Self {
            queries: op("query_all_gather")?,
            candidates: op("candidate_exchange")?,
            per_rank,
        })
    }

    fn compile(&self, builder: &mut CostTreeBuilder) -> Vec<CostNode> {
        vec![
            self.queries.compile(builder),
            self.candidates.compile(builder),
        ]
    }

    /// `rows` is each rank's sharded query rows (empty: no sharded chunk).
    fn eval(&self, rows: &[u32], ev: &mut Evaluator) {
        let scaled = |bytes: u32| -> Vec<u32> {
            let row_bytes = INDEXER_SHARD_ROW_VALUES * 2;
            rows.iter()
                .map(|&r| (u64::from(r) * u64::from(bytes)).div_ceil(u64::from(row_bytes)) as u32)
                .collect()
        };
        for (op, bytes) in [
            (&self.queries, INDEXER_SHARD_QUERY_BYTES),
            (
                &self.candidates,
                INDEXER_SHARD_CANDIDATE_BYTES * self.per_rank,
            ),
        ] {
            let input = MoeEpCollectiveKernelInput {
                per_rank_tokens: scaled(bytes),
            };
            let metrics = if input.per_rank_tokens.iter().all(|&r| r == 0) {
                LeafMetrics::ZERO
            } else {
                op.kernel.eval(&input)
            };
            ev.push(metrics, || input.into());
        }
    }
}

/// How the routed tokens reach the experts and come back.
enum ExpertPath {
    /// vLLM's quantized all-gather, the routed experts and the bf16
    /// reduce-scatter, with the shared expert outside them.
    Measured {
        dispatch: Op<MoeEpQuantizedAllGatherKernel>,
        /// One per EP rank, ordered by identity-free active-expert workload.
        routed_experts: Vec<Op<Nvfp4FusedMoeKernel>>,
        combine: Op<MoeEpReduceScatterKernel>,
    },
    /// DeepGEMM's mega MoE: one launch per rank, shared expert included.
    Mega(Op<MegaMoeKernel>),
}

impl DpSparseLayer {
    fn build(
        name: String,
        attention: VllmGlm52DsaAttnLocalWorkletResolved,
        resolved: &Glm52VllmNvfp4DpAttnResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        // Every rank's worklet keeps the TP/EP graph's slot names. Each one's
        // quantization leaf is the same kernel; only the first is used, once
        // per rank, on that rank's own tokens.
        let experts = resolved
            .routed_experts
            .iter()
            .map(|rank| {
                Nvfp4MoeLocalWorklet::build(
                    format!("{name}.moe.routed_experts"),
                    rank.clone(),
                    bridge,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let input_quant = experts
            .first()
            .and_then(|expert| expert.quant.as_ref())
            .map(|quant| Op::new(quant.name.clone(), Arc::clone(&quant.kernel)))
            .ok_or_else(|| fit_failed("no routed-expert rank to quantize for"))?;
        let attention =
            VllmGlm52DsaAttnLocalWorklet::build(format!("{name}.attention"), attention, bridge)?;
        // An IndexShare layer keeps no index cache: nothing to all-gather.
        let cp = resolved
            .dsa_cp
            .as_ref()
            .map(|config| {
                DsaCpLayerExchange::build_with(&name, config, attention.indexer.is_some(), bridge)
            })
            .transpose()?;
        let shard = match (&resolved.indexer_shard, attention.indexer.is_some()) {
            (Some(config), true) => Some(IndexerShardExchange::build(
                &name,
                config,
                resolved.parallel.indexer_shard_candidates,
                bridge,
            )?),
            _ => None,
        };
        Ok(Self {
            attention,
            cp,
            shard,
            router: Glm52MoeRouterLocalWorklet::build(
                format!("{name}.moe.router"),
                resolved.local.sparse_router.clone(),
                bridge,
            )?,
            shared_expert: Glm52SharedExpertLocalWorklet::build(
                format!("{name}.moe.shared_expert"),
                resolved.local.shared_expert.clone(),
                bridge,
            )?,
            input_quant,
            experts: match &resolved.mega_moe {
                Some(mega) => ExpertPath::Mega(build_atomic(
                    format!("{name}.moe.mega_moe"),
                    mega.clone(),
                    MegaMoeKernel::build,
                    bridge,
                )?),
                None => ExpertPath::Measured {
                    dispatch: build_atomic(
                        format!("{name}.moe.dispatch_ep_all_gather"),
                        resolved.dispatch.clone(),
                        MoeEpQuantizedAllGatherKernel::build,
                        bridge,
                    )?,
                    routed_experts: experts.into_iter().map(|expert| expert.fused_moe).collect(),
                    combine: build_atomic(
                        format!("{name}.moe.combine_ep_reduce_scatter"),
                        resolved.combine.clone(),
                        MoeEpReduceScatterKernel::build,
                        bridge,
                    )?,
                },
            },
            ranks: resolved.routed_experts.len(),
            name,
        })
    }

    fn ranks(&self) -> usize {
        self.ranks
    }

    /// Leaves are numbered in the order they are declared here, and `eval`
    /// pushes them in the same order.
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let ranks = self.ranks();
        if let ExpertPath::Mega(mega) = &self.experts {
            let rank_leaves = |builder: &mut CostTreeBuilder| {
                (0..ranks)
                    .map(|_| {
                        let attention = self.attention.compile(builder);
                        let rest = vec![
                            self.router.compile(builder),
                            self.input_quant.compile(builder),
                        ];
                        (attention, rest)
                    })
                    .collect::<Vec<_>>()
            };
            let local = labeled_max(
                format!(
                    "{} rank-local segment [Max over DP ranks: attention -> router + select -> \
                     NVFP4 mega MoE input staging]",
                    self.name
                ),
                rank_leaves(builder)
                    .into_iter()
                    .map(|(attention, rest)| {
                        let mut leaves = vec![attention];
                        leaves.extend(rest);
                        CostNode::Sum(leaves)
                    })
                    .collect(),
            );
            let mut body = vec![local];
            if let Some(exchange) = &self.cp {
                let leaves = rank_leaves(builder);
                body.push(self.compile_cp(exchange, leaves, builder));
            }
            if let Some(shard) = &self.shard {
                body.extend(shard.compile(builder));
            }
            body.push(mega.compile(builder));
            return CostNode::Labeled {
                label: format!(
                    "{} [sparse layer; DP attention x{ranks}; EP={ranks} DeepGEMM nvfp4 mega MoE \
                     (dispatch, routed + shared experts, combine; one launch per rank)]",
                    self.name
                ),
                child: Box::new(CostNode::Sum(body)),
            };
        }
        let ExpertPath::Measured {
            dispatch,
            routed_experts,
            combine,
        } = &self.experts
        else {
            unreachable!("the mega MoE returned above");
        };
        let rank_leaves = |builder: &mut CostTreeBuilder| {
            (0..ranks)
                .map(|_| {
                    let attention = self.attention.compile(builder);
                    let rest = vec![
                        self.router.compile(builder),
                        self.shared_expert.compile(builder),
                        self.input_quant.compile(builder),
                    ];
                    (attention, rest)
                })
                .collect::<Vec<_>>()
        };
        let local = labeled_max(
            format!(
                "{} rank-local segment [Max over DP ranks: attention -> router + select -> \
                 serial shared expert -> NVFP4 input quant]",
                self.name
            ),
            rank_leaves(builder)
                .into_iter()
                .map(|(attention, rest)| {
                    let mut leaves = vec![attention];
                    leaves.extend(rest);
                    CostNode::Sum(leaves)
                })
                .collect(),
        );
        let cp = self
            .cp
            .as_ref()
            .map(|exchange| self.compile_cp(exchange, rank_leaves(builder), builder));
        let shard = self.shard.as_ref().map(|shard| shard.compile(builder));
        let aux_shared = labeled_max(
            format!(
                "{}.moe.shared_expert on the auxiliary stream [Max over DP ranks; <= {} local tokens]",
                self.name, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
            ),
            (0..ranks)
                .map(|_| self.shared_expert.compile(builder))
                .collect(),
        );
        let dispatch = dispatch.compile(builder);
        let routed = labeled_max(
            format!(
                "{}.moe.routed_experts [Max over EP ranks; every gathered token]",
                self.name
            ),
            routed_experts
                .iter()
                .map(|expert| expert.compile(builder))
                .collect(),
        );
        let combine = combine.compile(builder);
        let exchange = CostNode::Labeled {
            label: format!(
                "{}.moe exchange [quantized all-gather -> routed experts -> reduce-scatter, \
                 auxiliary-stream shared expert alongside]",
                self.name
            ),
            child: Box::new(CostNode::Parallel {
                overlap: 1.0,
                children: vec![aux_shared, CostNode::Sum(vec![dispatch, routed, combine])],
            }),
        };
        let mut body = vec![local];
        body.extend(cp);
        if let Some(shard) = shard {
            body.extend(shard);
        }
        body.push(exchange);
        CostNode::Labeled {
            label: format!(
                "{} [sparse layer; DP attention x{ranks}; EP={ranks} NVFP4 routed experts]",
                self.name
            ),
            child: Box::new(CostNode::Sum(body)),
        }
    }

    /// The context-parallel shape of the layer's rank-local segment, beside
    /// the rank-local one: the same rank leaves (minted in the same order,
    /// so eval copies them), split at the hidden scatter before attention
    /// and the KV all-gathers and output gather after it. Exactly one shape
    /// is non-zero per step.
    fn compile_cp(
        &self,
        exchange: &DsaCpLayerExchange,
        rank_leaves: Vec<(CostNode, Vec<CostNode>)>,
        builder: &mut CostTreeBuilder,
    ) -> CostNode {
        compile_cp_shape(&self.name, exchange, rank_leaves, builder)
    }

    fn eval(&self, batch: &DpBatch, ev: &mut Evaluator) {
        if let ExpertPath::Mega(mega) = &self.experts {
            let local = ev.filled();
            for (group, &rows) in batch.groups.iter().zip(&batch.rows) {
                self.attention.eval(&group.attention_input, ev);
                self.router.eval_with_post_attn_norm(
                    &Glm52MoeRouterLocalWorkletInput { batch_tokens: rows },
                    true,
                    ev,
                );
                eval_atomic_or_zero(
                    &self.input_quant,
                    Nvfp4QuantKernelInput { num_tokens: rows },
                    rows == 0,
                    ev,
                );
            }
            if let Some(exchange) = &self.cp {
                eval_cp_shape(exchange, local..ev.filled(), batch, ev);
            }
            if let Some(shard) = &self.shard {
                shard.eval(&batch.shard_rows, ev);
            }
            // Every rank enters with its collective rows (the common graph
            // size when padded, an idle rank's one-token dummy batch eager)
            // and routes only its real tokens.
            let routed: Vec<u32> = batch
                .groups
                .iter()
                .zip(&batch.collective_tokens)
                .map(|(group, &entered)| group.batch_tokens.min(entered))
                .collect();
            eval_atomic_or_zero(
                mega,
                MegaMoeKernelInput::from_rank_rows(&batch.collective_tokens, &routed),
                batch.gathered_tokens == 0,
                ev,
            );
            return;
        }
        let ExpertPath::Measured {
            dispatch,
            routed_experts,
            combine,
        } = &self.experts
        else {
            unreachable!("the mega MoE returned above");
        };
        let local = ev.filled();
        for (group, &rows) in batch.groups.iter().zip(&batch.rows) {
            self.attention.eval(&group.attention_input, ev);
            // No all-reduce owns the post-attention residual RMSNorm at TP1.
            self.router.eval_with_post_attn_norm(
                &Glm52MoeRouterLocalWorkletInput { batch_tokens: rows },
                true,
                ev,
            );
            self.shared_expert.eval_or_zero(
                &Glm52SharedExpertLocalWorkletInput { batch_tokens: rows },
                shares_aux_stream(rows),
                ev,
            );
            eval_atomic_or_zero(
                &self.input_quant,
                Nvfp4QuantKernelInput { num_tokens: rows },
                rows == 0,
                ev,
            );
        }
        if let Some(exchange) = &self.cp {
            eval_cp_shape(exchange, local..ev.filled(), batch, ev);
        }
        if let Some(shard) = &self.shard {
            shard.eval(&batch.shard_rows, ev);
        }
        for &rows in &batch.rows {
            self.shared_expert.eval_or_zero(
                &Glm52SharedExpertLocalWorkletInput { batch_tokens: rows },
                !shares_aux_stream(rows),
                ev,
            );
        }
        let idle = batch.gathered_tokens == 0;
        eval_atomic_or_zero(
            dispatch,
            MoeEpCollectiveKernelInput {
                per_rank_tokens: batch.collective_tokens.clone(),
            },
            idle,
            ev,
        );
        for expert in routed_experts {
            eval_atomic_or_zero(
                expert,
                Nvfp4FusedMoeKernelInput {
                    num_tokens: batch.gathered_tokens,
                },
                idle,
                ev,
            );
        }
        eval_atomic_or_zero(
            combine,
            MoeEpCollectiveKernelInput {
                per_rank_tokens: batch.collective_tokens.clone(),
            },
            idle,
            ev,
        );
    }
}

/// A layer's context-parallel shape over `rank_leaves` (each rank's
/// attention, then the rest of its rank-local segment), minted before the
/// exchange's leaves: scatter -> attention -> all-gathers -> gather -> rest.
fn compile_cp_shape(
    name: &str,
    exchange: &DsaCpLayerExchange,
    rank_leaves: Vec<(CostNode, Vec<CostNode>)>,
    builder: &mut CostTreeBuilder,
) -> CostNode {
    let (attention, rest): (Vec<_>, Vec<_>) = rank_leaves
        .into_iter()
        .map(|(attention, rest)| (attention, CostNode::Sum(rest)))
        .unzip();
    let mut sections = vec![
        exchange.compile_scatter(builder),
        labeled_max(
            format!("{name} DSA context parallel [Max over DP ranks: own requests and segments]"),
            attention,
        ),
    ];
    sections.extend(exchange.compile_after(builder));
    sections.push(labeled_max(
        format!("{name} after the output gather [Max over DP ranks]"),
        rest,
    ));
    CostNode::Labeled {
        label: format!(
            "{name} [DSA context parallel: hidden scatter -> attention -> KV all-gathers -> \
             output gather -> rank-local rest; zero without a context-parallel chunk]"
        ),
        child: Box::new(CostNode::Sum(sections)),
    }
}

/// Fill [`compile_cp_shape`]'s slots: a copy of the rank-local slots written
/// since `local`, then the exchange; zero the shape this step does not run.
fn eval_cp_shape(
    exchange: &DsaCpLayerExchange,
    local: std::ops::Range<usize>,
    batch: &DpBatch,
    ev: &mut Evaluator,
) {
    ev.push_copy(local.clone());
    let none = DsaCpTraffic::default();
    let traffic = batch.cp.as_ref().unwrap_or(&none);
    exchange.eval_scatter(traffic, ev);
    exchange.eval_after(traffic, ev);
    let context_parallel = local.end..ev.filled();
    ev.zero_range(if batch.cp.is_some() {
        local
    } else {
        context_parallel
    });
}

/// vLLM moves the shared expert to its auxiliary stream only for small batches.
fn shares_aux_stream(local_tokens: u32) -> bool {
    local_tokens > 0 && local_tokens <= SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD
}

fn labeled_max(label: String, children: Vec<CostNode>) -> CostNode {
    CostNode::Labeled {
        label,
        child: Box::new(CostNode::Max {
            overlap: 1.0,
            children,
        }),
    }
}

/// One iteration's attention groups, one per DP rank, and what the expert
/// exchange sees of them.
struct DpBatch {
    groups: Vec<NormalizedGroup>,
    /// Rows each rank's kernels outside attention run on: the shared CUDA
    /// graph size when the step replays graphs, else the rank's own batch
    /// (zero on an idle rank, whose dummy compute is not billed).
    rows: Vec<u32>,
    /// Tokens each rank contributes to the gather and receives from the
    /// scatter: the shared graph size when padded, else its batch, or vLLM's
    /// one-token dummy batch when it has none.
    collective_tokens: Vec<u32>,
    /// Every token the routed experts see on each rank; zero only when no
    /// rank has work.
    gathered_tokens: u32,
    /// Each rank's HiSparse miss copy; empty without HiSparse.
    hisparse: Vec<HisparseRankStep>,
    /// The step's context-parallel traffic; `None` without a
    /// context-parallel chunk (the rank-local shape runs).
    cp: Option<DsaCpTraffic>,
    /// Each rank's sharded indexer query rows (empty without sharding).
    shard_rows: Vec<u32>,
}

/// vLLM's DP step agreement (`vllm/v1/worker/dp_utils.py`
/// `_synchronize_dp_ranks`): each rank, an idle one with its one-token dummy
/// batch, dispatches a CUDA graph only if its count fits the largest captured
/// size; the ranks keep the minimum mode, and pad to the largest padded count
/// unless that minimum is eager. Padding is monotone, so the shared size is
/// the busiest rank's graph. `None`: the step runs eager and ragged.
fn dp_graph_rows(sorted_capture_sizes: &[u32], collective_tokens: &[u32]) -> Option<u32> {
    let busiest = collective_tokens.iter().copied().max()?;
    let largest = sorted_capture_sizes.last().copied()?;
    (busiest > 0 && busiest <= largest).then(|| graph_padded_tokens(sorted_capture_sizes, busiest))
}

fn normalize_input(
    input: &UnifiedArchInput,
    ep_size: u16,
    verify_width: u32,
    max_model_len: u32,
    sorted_capture_sizes: &[u32],
) -> Result<DpBatch, String> {
    let ranks = usize::from(ep_size);
    if input.groups.len() != ranks {
        return Err(format!(
            "expected one attention group per data-parallel rank ({ranks}), got {}",
            input.groups.len()
        ));
    }
    let mut groups = input
        .groups
        .iter()
        .enumerate()
        .map(|(index, group)| normalize_group(index, group, verify_width, max_model_len))
        .collect::<Result<Vec<_>, _>>()?;
    if !input.tokens_per_source_rank.is_empty() {
        let expected: Vec<u32> = groups.iter().map(|group| group.batch_tokens).collect();
        if input.tokens_per_source_rank != expected {
            return Err(format!(
                "tokens_per_source_rank {:?} must equal the groups' batch tokens {expected:?}",
                input.tokens_per_source_rank
            ));
        }
    }
    let cp = if input.dsa_cp.is_empty() {
        None
    } else {
        Some(context_parallel(input, &mut groups, verify_width)?)
    };
    let any_work = groups.iter().any(|group| group.batch_tokens > 0);
    let mut collective_tokens: Vec<u32> = groups
        .iter()
        .map(|group| match (any_work, group.batch_tokens) {
            (false, _) => 0,
            (true, 0) => 1,
            (true, tokens) => tokens,
        })
        .collect();
    let rows = match dp_graph_rows(sorted_capture_sizes, &collective_tokens) {
        Some(padded) => {
            collective_tokens.fill(padded);
            vec![padded; ranks]
        }
        None => groups.iter().map(|group| group.batch_tokens).collect(),
    };
    let gathered_tokens = collective_tokens
        .iter()
        .try_fold(0_u32, |sum, &tokens| sum.checked_add(tokens))
        .ok_or_else(|| "gathered token sum overflows u32".to_string())?;
    Ok(DpBatch {
        groups,
        rows,
        collective_tokens,
        gathered_tokens,
        hisparse: Vec::new(),
        cp,
        shard_rows: Vec::new(),
    })
}

/// Shard the indexer of every prefill chunk whose context before it is at
/// least `min_context` and at least 7x its append (module doc): each rank's
/// indexer then scores its own unsharded chunks, every sharded query
/// against its 1/8 of the keys, and merges its own sharded queries'
/// candidates. Returns each rank's sharded query rows.
fn shard_indexer(groups: &mut [NormalizedGroup], min_context: u32, per_rank: u32) -> Vec<u32> {
    let ranks = groups.len() as u32;
    let merge_keys = ranks * per_rank;
    let sharded = |(queries, cache): (u32, u32)| {
        let prefix = cache - queries;
        prefix >= min_context && prefix >= 7 * queries
    };
    let shard_pairs: Vec<(u32, u32)> = groups
        .iter()
        .flat_map(|group| {
            group
                .attention_input
                .prefill_query_cache_pairs
                .iter()
                .copied()
        })
        .filter(|&pair| sharded(pair))
        .map(|(queries, cache)| (queries, cache.div_ceil(ranks).max(queries)))
        .collect();
    let mut rows = vec![0; groups.len()];
    if shard_pairs.is_empty() {
        return rows;
    }
    for (rank, group) in groups.iter_mut().enumerate() {
        let attention = &mut group.attention_input;
        let mut pairs: Vec<(u32, u32)> = Vec::new();
        for &pair in &attention.prefill_query_cache_pairs {
            if sharded(pair) {
                rows[rank] += pair.0;
                pairs.push((pair.0, merge_keys.max(pair.0)));
            } else {
                pairs.push(pair);
            }
        }
        pairs.extend(shard_pairs.iter().copied());
        attention.indexer_logits_pairs = Some(pairs);
    }
    rows
}

/// Check the step's context-parallel chunks against `input`, move them in
/// `groups`, and total their traffic (`broadcast_bytes` left for the model).
///
/// Each owner's chunk leaves its attention and each segment joins its rank's
/// as a prefill (whatever its length: a one-token segment is a slice of a
/// prefill chunk, not a request extending by one token). A whole-layer chunk
/// also moves its rows (`batch_tokens`: embedding, router, experts) to the
/// segments' ranks, keeps its logits row with the owner, and scatters and
/// gathers no hidden rows.
fn context_parallel(
    input: &UnifiedArchInput,
    groups: &mut [NormalizedGroup],
    verify_width: u32,
) -> Result<DsaCpTraffic, String> {
    let dp = groups.len();
    let mut traffic = DsaCpTraffic {
        owner_peer_rows: Vec::new(),
        latent_rows: vec![0; dp],
        indexer_rows: vec![0; dp],
        broadcast_bytes: Vec::new(),
    };
    let mut moved_rows = vec![0_u32; dp];
    let mut segment_rows = vec![0_u32; dp];
    for (index, chunk) in input.dsa_cp.iter().enumerate() {
        let owner = usize::from(chunk.owner);
        let &(prefix, append) = input
            .groups
            .get(owner)
            .and_then(|group| group.prefill_chunk_pairs.get(chunk.pair_index as usize))
            .ok_or_else(|| {
                format!(
                    "DSA context-parallel chunk {index} names owner {owner} pair {}, which the \
                     input does not have",
                    chunk.pair_index
                )
            })?;
        if input.dsa_cp[..index]
            .iter()
            .any(|earlier| earlier.owner == chunk.owner && earlier.pair_index == chunk.pair_index)
        {
            return Err(format!(
                "DSA context-parallel chunk {index} repeats an earlier one"
            ));
        }
        let mut next = prefix;
        for segment in &chunk.segments {
            if usize::from(segment.rank) >= dp || segment.tokens == 0 || segment.prefix != next {
                return Err(format!(
                    "DSA context-parallel chunk {index}: segments must be non-empty, on ranks \
                     below {dp} and contiguous from the chunk's prefix {prefix}"
                ));
            }
            next += segment.tokens;
            let rank = usize::from(segment.rank);
            traffic.latent_rows[rank] += segment.tokens;
            traffic.indexer_rows[rank] += segment.tokens;
        }
        if next != prefix + append {
            return Err(format!(
                "DSA context-parallel chunk {index}: segments cover {} of {append} tokens",
                next - prefix
            ));
        }
        if chunk.scope == DsaCpScope::Layer {
            moved_rows[owner] += append;
            for segment in &chunk.segments {
                segment_rows[usize::from(segment.rank)] += segment.tokens;
            }
            continue;
        }
        let peer_rows = match traffic
            .owner_peer_rows
            .iter_mut()
            .position(|(existing, _)| *existing == chunk.owner)
        {
            Some(position) => &mut traffic.owner_peer_rows[position].1,
            None => {
                traffic.owner_peer_rows.push((chunk.owner, vec![0; dp - 1]));
                &mut traffic.owner_peer_rows.last_mut().unwrap().1
            }
        };
        for segment in &chunk.segments {
            let rank = usize::from(segment.rank);
            if rank != owner {
                // Peers in rank order without the owner.
                peer_rows[if rank < owner { rank } else { rank - 1 }] += segment.tokens;
            }
        }
    }
    for (rank, (group, source)) in groups.iter_mut().zip(&input.groups).enumerate() {
        let moved: Vec<usize> = input
            .dsa_cp
            .iter()
            .filter(|chunk| usize::from(chunk.owner) == rank)
            .map(|chunk| chunk.pair_index as usize)
            .collect();
        let segments: Vec<(u32, u32)> = input
            .dsa_cp
            .iter()
            .flat_map(|chunk| &chunk.segments)
            .filter(|segment| usize::from(segment.rank) == rank)
            .map(|segment| (segment.tokens, segment.prefix + segment.tokens))
            .collect();
        if moved.is_empty() && segments.is_empty() {
            continue;
        }
        let own: Vec<(u32, u32)> = source
            .prefill_chunk_pairs
            .iter()
            .enumerate()
            .filter(|(index, _)| !moved.contains(index))
            .map(|(_, &(prefix, append))| (append, prefix + append))
            .collect();
        let mut attention = attention_input(own, source.decode_kv_lens.clone(), verify_width, true);
        attention.num_new_tokens += segments.iter().map(|&(tokens, _)| tokens).sum::<u32>();
        attention.prefill_query_cache_pairs.extend(segments);
        group.attention_input = attention;
        group.batch_tokens = group.batch_tokens - moved_rows[rank] + segment_rows[rank];
    }
    Ok(traffic)
}

/// A rank's attention input for the water-fill probe: its own chunks split
/// the way vLLM's metadata does, then the context-parallel `segments` as
/// prefills.
fn attention_with_segments(
    prefill_chunk_pairs: &[(u32, u32)],
    segments: &[(u32, u32)],
    decode_kv_lens: &[u32],
    verify_width: u32,
) -> VllmGlm52DsaAttnLocalWorkletInput {
    let own = prefill_chunk_pairs
        .iter()
        .map(|&(prefix, append)| (append, prefix + append))
        .collect();
    let mut attention = attention_input(own, decode_kv_lens.to_vec(), verify_width, true);
    attention.num_new_tokens += segments.iter().map(|&(_, tokens)| tokens).sum::<u32>();
    attention.prefill_query_cache_pairs.extend(
        segments
            .iter()
            .map(|&(prefix, tokens)| (tokens, prefix + tokens)),
    );
    attention
}

/// The whole replica: `ep_size` GPUs, each its own attention DP rank.
pub struct Glm52VllmNvfp4DpAttnDsaMoeModel {
    name: String,
    ep_size: u16,
    max_model_len: u32,
    embedding: Op<ElementwiseKernel>,
    dense_attention: VllmGlm52DsaAttnLocalWorklet,
    dense_ffn: Glm52DenseFfnLocalWorklet,
    initial_shared: DpSparseLayer,
    cycle_full: DpSparseLayer,
    cycle_shared: DpSparseLayer,
    final_norm: Op<ResidualRmsNormKernel>,
    /// Full vocabulary: a TP1 `ParallelLMHead` shards nothing.
    lm_head: Op<SingleGemmKernel>,
    kv_cache_layout: KvCacheLayout,
    /// Query rows each decode request presents: 1, or `draft_tokens + 1` for
    /// the target of a DFlash2 verify.
    verify_width: u32,
    cudagraph_capture_sizes: Vec<u32>,
    /// SGLang HiSparse KV offload (see [`Self::with_hisparse`]); `None` keeps
    /// the whole cache on the GPU.
    hisparse: Option<HisparseConfig>,
    host_offload: Option<KvHostOffload>,
    /// The dense layers' context-parallel collectives (`Some` under
    /// `dsa_context_parallel`).
    dense_cp: Option<DsaCpLayerExchange>,
    /// `Some` under `dsa_context_parallel`.
    dsa_cp: Option<DsaCpModel>,
    /// Compiled with `layer_context_parallel`: prices whole-layer chunks.
    layer_context_parallel: bool,
    /// The dense layers' sharded indexer exchange.
    dense_shard: Option<IndexerShardExchange>,
    /// `indexer_shard_min_context`.
    indexer_shard_min_context: Option<u32>,
    /// `indexer_shard_candidates`.
    indexer_shard_candidates: u32,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
}

/// What the context-parallel shape needs beyond the layers' exchanges.
struct DsaCpModel {
    broadcast: DsaCpPrefixBroadcast,
    /// A full-index and an IndexShare layer's attention, each on its own
    /// tree, to price a rank's attention for the water-fill split.
    probe_full: DsaProbe,
    probe_shared: DsaProbe,
    /// What a peer holds of a request: the whole cache (every layer is DSA).
    copy_layout: KvCacheLayout,
    /// [`IterwiseUnifiedModel::dsa_cp_row_ms_per_token`], measured on the
    /// built model ([`Glm52VllmNvfp4DpAttnDsaMoeModel::row_ms_per_token`])
    /// the first time a split asks.
    layer_row_ms_per_token: std::sync::OnceLock<f64>,
}

struct DsaProbe {
    worklet: VllmGlm52DsaAttnLocalWorklet,
    flat: Vec<FlatCostNode>,
    slots: usize,
}

impl DsaProbe {
    fn build(
        name: String,
        attention: &VllmGlm52DsaAttnLocalWorkletResolved,
        bridge: &PerfApiBridge,
    ) -> Result<Self, BuildError> {
        let worklet = VllmGlm52DsaAttnLocalWorklet::build(name, attention.clone(), bridge)?;
        let mut builder = CostTreeBuilder::new();
        let root = worklet.compile(&mut builder);
        let tree = builder.finish(root);
        Ok(Self {
            worklet,
            flat: tree.flatten(),
            slots: tree.n_slots(),
        })
    }

    fn time_ms(&self, input: &VllmGlm52DsaAttnLocalWorkletInput) -> f64 {
        let mut slots = vec![LeafMetrics::ZERO; self.slots];
        let mut scratch = Vec::new();
        let mut evaluator = Evaluator::new(&mut slots);
        self.worklet.eval(input, &mut evaluator);
        drop(evaluator);
        f64::from(
            CostTree::aggregate(&self.flat, &slots, &mut scratch)
                .m
                .time_ms,
        )
    }
}

impl DsaCpModel {
    /// Bytes of the cache of `tokens` context tokens, every layer: the
    /// prefix a broadcast moves.
    fn prefix_bytes(&self, tokens: u32) -> u64 {
        self.copy_layout
            .parts
            .iter()
            .map(|part| part.one_copy_bytes_at(u64::from(tokens)))
            .sum()
    }
}

pub fn build(
    name: String,
    resolved: Glm52VllmNvfp4DpAttnResolved,
    bridge: &PerfApiBridge,
) -> Result<Glm52VllmNvfp4DpAttnDsaMoeModel, BuildError> {
    let recipe = &resolved.local.raw_cfg;
    if recipe.parallel.ep_size != 1 || recipe.parallel.nvl_num_gpu != 1 {
        return Err(fit_failed(format!(
            "the per-GPU recipe must be TP1, got ep_size {} and nvl_num_gpu {}",
            recipe.parallel.ep_size, recipe.parallel.nvl_num_gpu
        )));
    }
    // A verify is supported only for a proposer outside this graph: the MTP
    // layer's draft passes are not modeled under data-parallel attention.
    if recipe.mtp_mode != Glm52MtpMode::Off {
        return Err(fit_failed(
            "data-parallel attention does not run the MTP layer",
        ));
    }
    let verify_width = match recipe.speculative_draft_tokens {
        None => 1,
        Some(draft_tokens) => draft_tokens
            .checked_add(1)
            .filter(|&width| width > 1)
            .ok_or_else(|| fit_failed("speculative draft_tokens must be in 1..u32::MAX"))?,
    };
    let ep_size = resolved.parallel.ep_size;
    if resolved.routed_experts.len() != usize::from(ep_size)
        || resolved.dispatch.num_gpus != u32::from(ep_size)
        || resolved.combine.num_gpus != u32::from(ep_size)
    {
        return Err(fit_failed(format!(
            "the expert shards and collectives must span ep_size {ep_size} ranks"
        )));
    }
    let local = &resolved.local;
    let sparse = |section: &str, attention: &VllmGlm52DsaAttnLocalWorkletResolved| {
        DpSparseLayer::build(
            format!("{name}.body.{section}"),
            attention.clone(),
            &resolved,
            bridge,
        )
    };
    let initial_shared = sparse(
        "sparse_initial_index_share",
        &local.initial_shared_attention,
    )?;
    let cycle_full = sparse("sparse_cycle_full_index", &local.cycle_full_attention)?;
    let cycle_shared = sparse("sparse_cycle_index_share", &local.cycle_shared_attention)?;
    let kv_cache_layout = kv_cache_layout(1, Glm52MtpMode::Off);
    let (dense_cp, dsa_cp) = match &resolved.dsa_cp {
        None => (None, None),
        Some(config) => (
            Some(DsaCpLayerExchange::build_with(
                &format!("{name}.body.dense_full_index"),
                config,
                true,
                bridge,
            )?),
            Some(DsaCpModel {
                broadcast: DsaCpPrefixBroadcast::build(&name, config, bridge)?,
                probe_full: DsaProbe::build(
                    format!("{name}.dsa_cp_split_probe.full_index"),
                    &local.cycle_full_attention,
                    bridge,
                )?,
                probe_shared: DsaProbe::build(
                    format!("{name}.dsa_cp_split_probe.index_share"),
                    &local.cycle_shared_attention,
                    bridge,
                )?,
                copy_layout: kv_cache_layout.clone(),
                layer_row_ms_per_token: std::sync::OnceLock::new(),
            }),
        ),
    };
    let mut model = Glm52VllmNvfp4DpAttnDsaMoeModel {
        embedding: build_atomic(
            format!("{name}.main.embedding"),
            local.embedding.clone(),
            ElementwiseKernel::build,
            bridge,
        )?,
        dense_attention: VllmGlm52DsaAttnLocalWorklet::build(
            format!("{name}.body.dense_full_index.attention"),
            local.dense_full_index_attention.clone(),
            bridge,
        )?,
        dense_ffn: Glm52DenseFfnLocalWorklet::build(
            format!("{name}.body.dense_full_index.ffn"),
            local.dense_ffn.clone(),
            bridge,
        )?,
        initial_shared,
        cycle_full,
        cycle_shared,
        final_norm: build_atomic(
            format!("{name}.main.final_residual_rms_norm"),
            local.final_norm.clone(),
            ResidualRmsNormKernel::build,
            bridge,
        )?,
        lm_head: build_atomic(
            format!("{name}.main.lm_head"),
            local.lm_head.clone(),
            SingleGemmKernel::build,
            bridge,
        )?,
        // A token's whole cache lives on the one rank that admitted it.
        kv_cache_layout,
        dense_cp,
        dsa_cp,
        layer_context_parallel: resolved.parallel.layer_context_parallel,
        dense_shard: resolved
            .indexer_shard
            .as_ref()
            .map(|config| {
                IndexerShardExchange::build(
                    &format!("{name}.body.dense_full_index"),
                    config,
                    resolved.parallel.indexer_shard_candidates,
                    bridge,
                )
            })
            .transpose()?,
        indexer_shard_min_context: resolved.parallel.indexer_shard_min_context,
        indexer_shard_candidates: resolved.parallel.indexer_shard_candidates,
        name,
        ep_size,
        max_model_len: recipe.parallel.max_model_len,
        verify_width,
        cudagraph_capture_sizes: resolved.parallel.cudagraph_capture_sizes.clone(),
        hisparse: None,
        host_offload: None,
        cost_flat: Vec::new(),
        n_slots: 0,
    };
    model.recompile();
    Ok(model)
}

impl Glm52VllmNvfp4DpAttnDsaMoeModel {
    pub fn ep_size(&self) -> u16 {
        self.ep_size
    }

    pub fn verify_width(&self) -> u32 {
        self.verify_width
    }

    pub fn max_model_len(&self) -> u32 {
        self.max_model_len
    }

    fn recompile(&mut self) {
        let tree = self.cost_tree();
        self.cost_flat = tree.flatten();
        self.n_slots = tree.n_slots();
    }

    /// Serve the cache through SGLang HiSparse (`arch::hisparse`): each rank
    /// keeps every full-index layer's indexer keys and a `buffer_tokens`
    /// latent buffer per request on the GPU, the whole latent cache in its
    /// share of the node's host DRAM (`nvl_num_gpu` GPUs per node unless the
    /// config says otherwise), and pays the exposed host -> device miss copy
    /// as one more `Max` over ranks per step. Kernels are unchanged.
    pub fn with_hisparse(
        mut self,
        config: HisparseConfig,
        nvl_num_gpu: u16,
    ) -> Result<Self, BuildError> {
        config.validate().map_err(fit_failed)?;
        if self.dsa_cp.is_some() {
            return Err(fit_failed(
                "DSA context parallelism copies a request's GPU cache to every rank; it is not \
                 modeled with HiSparse's host-resident latent",
            ));
        }
        let latent_bytes_per_token =
            u64::from(ep_graph::NUM_LAYERS) * ep_graph::mla_bytes_per_layer_token();
        // A token's indexer keys stay on the GPU: one per full-index layer
        // (IndexShare layers build no indexer and cache no key).
        self.kv_cache_layout
            .parts
            .retain(|part| part.name != ep_graph::MLA_LATENT_PART);
        let host_offload = config.kv_host_offload(latent_bytes_per_token, 0, nvl_num_gpu, 1);
        // In its place each request holds a fixed latent buffer on the GPU.
        self.kv_cache_layout.parts.push(
            KvCachePart::per_request(
                crate::arch::hisparse::DEVICE_BUFFER_PART,
                host_offload.device_bytes_per_request,
                crate::arch::kv_layout::KvPrecision::FP8_E4M3,
            )
            .not_prefix_reusable(),
        );
        self.host_offload = Some(host_offload);
        self.hisparse = Some(config);
        self.recompile();
        Ok(self)
    }

    fn per_rank(
        &self,
        builder: &mut CostTreeBuilder,
        leaf: impl Fn(&mut CostTreeBuilder) -> CostNode,
    ) -> Vec<CostNode> {
        (0..self.ep_size).map(|_| leaf(builder)).collect()
    }

    pub fn cost_tree(&self) -> CostTree {
        let mut builder = CostTreeBuilder::new();
        let root = self.compile_root(&mut builder);
        builder.finish(root)
    }

    /// The whole graph as one node of `builder`, so a speculative model can
    /// compile it beside its proposer. Slots are declared in `eval_into` order.
    pub(crate) fn compile_root(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let embedding = labeled_max(
            format!("{}.main.embedding [Max over DP ranks]", self.name),
            self.per_rank(builder, |b| self.embedding.compile(b)),
        );
        let broadcast = self.dsa_cp.as_ref().map(|dsa_cp| CostNode::Labeled {
            label: format!(
                "{}.dsa_cp_prefix_broadcast [each owner's prefix cache to its peers, every layer \
                 in one buffer; zero without a context-parallel chunk]",
                self.name
            ),
            child: Box::new(dsa_cp.broadcast.compile(builder)),
        });
        let dense_ranks = |builder: &mut CostTreeBuilder| {
            (0..self.ep_size)
                .map(|_| {
                    (
                        self.dense_attention.compile(builder),
                        vec![self.dense_ffn.compile(builder)],
                    )
                })
                .collect::<Vec<_>>()
        };
        let dense_local = CostNode::Max {
            overlap: 1.0,
            children: dense_ranks(builder)
                .into_iter()
                .map(|(attention, ffn)| {
                    let mut leaves = vec![attention];
                    leaves.extend(ffn);
                    CostNode::Sum(leaves)
                })
                .collect(),
        };
        let dense_shard = self
            .dense_shard
            .as_ref()
            .map(|shard| shard.compile(builder));
        let dense_local = match dense_shard {
            None => dense_local,
            Some(leaves) => {
                let mut sum = vec![dense_local];
                sum.extend(leaves);
                CostNode::Sum(sum)
            }
        };
        let dense_body = match &self.dense_cp {
            None => dense_local,
            Some(exchange) => {
                let leaves = dense_ranks(builder);
                CostNode::Sum(vec![
                    dense_local,
                    compile_cp_shape(
                        &format!("{}.body.dense_full_index", self.name),
                        exchange,
                        leaves,
                        builder,
                    ),
                ])
            }
        };
        let dense = CostNode::Labeled {
            label: "layers 0..2: dense + full index (3 layers) [Max over DP ranks]".to_string(),
            child: Box::new(CostNode::Scale {
                n: NUM_DENSE_LAYERS,
                child: Box::new(dense_body),
            }),
        };
        let initial_shared = CostNode::Labeled {
            label: "layers 3..5: sparse + IndexShare (3 layers)".to_string(),
            child: Box::new(CostNode::Scale {
                n: NUM_INITIAL_SHARED_LAYERS,
                child: Box::new(self.initial_shared.compile(builder)),
            }),
        };
        let cycle = CostNode::Labeled {
            label: "layers 6..77: 18 cycles of full-index + 3 IndexShare".to_string(),
            child: Box::new(CostNode::Scale {
                n: NUM_SPARSE_CYCLES,
                child: Box::new(CostNode::Sum(vec![
                    self.cycle_full.compile(builder),
                    CostNode::Scale {
                        n: NUM_SHARED_PER_CYCLE,
                        child: Box::new(self.cycle_shared.compile(builder)),
                    },
                ])),
            }),
        };
        let head = labeled_max(
            format!(
                "{}.main output head [Max over DP ranks: final residual RMSNorm -> full-vocab lm_head]",
                self.name
            ),
            self.per_rank(builder, |b| {
                CostNode::Sum(vec![self.final_norm.compile(b), self.lm_head.compile(b)])
            }),
        );
        let mut sections = vec![embedding];
        sections.extend(broadcast);
        sections.extend([dense, initial_shared, cycle, head]);
        if let Some(hisparse) = &self.hisparse {
            sections.push(hisparse.compile(&self.name, self.ep_size, builder));
        }
        CostNode::Labeled {
            label: format!(
                "{} (Glm52VllmNvfp4DpAttnDsaMoeModel) [DP attention x{n} at TP1; EP{n} NVFP4 MoE; \
                 {} query row(s) per decode request; timing_context<={}]",
                self.name,
                self.verify_width,
                self.max_model_len,
                n = self.ep_size
            ),
            child: Box::new(CostNode::Sum(sections)),
        }
    }

    fn normalize(&self, input: &UnifiedArchInput) -> DpBatch {
        let mut batch = normalize_input(
            input,
            self.ep_size,
            self.verify_width,
            self.max_model_len,
            &self.cudagraph_capture_sizes,
        )
        .unwrap_or_else(|reason| panic!("invalid Glm52VllmNvfp4DpAttnDsaMoeModel input: {reason}"));
        // A step with context-parallel chunks keeps every indexer unsharded
        // (their segments already split the prefix scan).
        if let (Some(min_context), true) =
            (self.indexer_shard_min_context, input.dsa_cp.is_empty())
        {
            batch.shard_rows = shard_indexer(
                &mut batch.groups,
                min_context,
                self.indexer_shard_candidates,
            );
        }
        if let (Some(model), Some(traffic)) = (&self.dsa_cp, batch.cp.as_mut()) {
            let mut owners = vec![0_u64; usize::from(self.ep_size)];
            for chunk in &input.dsa_cp {
                owners[usize::from(chunk.owner)] +=
                    model.prefix_bytes(chunk.broadcast_prefix_tokens);
            }
            traffic.broadcast_bytes = owners;
        }
        if let Some(hisparse) = &self.hisparse {
            batch.hisparse = input
                .groups
                .iter()
                .map(|group| {
                    hisparse.rank_step(
                        &group.decode_kv_lens,
                        self.verify_width,
                        &group.prefill_chunk_pairs,
                        ep_graph::mla_bytes_per_layer_token(),
                        ep_graph::NUM_LAYERS,
                    )
                })
                .collect();
        }
        batch
    }

    /// Fill the slots of [`Self::compile_root`] for one iteration.
    pub(crate) fn eval_into(&self, input: &UnifiedArchInput, ev: &mut Evaluator) {
        self.eval_normalized(&self.normalize(input), ev);
    }

    /// See [`IterwiseUnifiedModel::check_input`].
    pub(crate) fn check_unified_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.check_context_parallel(&batch.dsa_cp)?;
        normalize_input(
            batch,
            self.ep_size,
            self.verify_width,
            self.max_model_len,
            &self.cudagraph_capture_sizes,
        )
        .map(|_| ())
    }

    fn check_context_parallel(&self, dsa_cp: &[DsaCpChunk]) -> Result<(), String> {
        if !dsa_cp.is_empty() && self.dsa_cp.is_none() {
            return Err("DSA context-parallel chunks need dsa_context_parallel".into());
        }
        if !self.layer_context_parallel
            && dsa_cp.iter().any(|chunk| chunk.scope == DsaCpScope::Layer)
        {
            return Err("whole-layer context-parallel chunks need layer_context_parallel".into());
        }
        Ok(())
    }

    /// [`IterwiseUnifiedModel::dsa_cp_row_ms_per_token`]; zero without
    /// context parallelism.
    pub(crate) fn dsa_cp_row_ms_per_token(&self) -> f64 {
        self.dsa_cp.as_ref().map_or(0.0, |model| {
            *model
                .layer_row_ms_per_token
                .get_or_init(|| self.row_ms_per_token())
        })
    }

    /// One rank's step time per row outside attention: the whole model on
    /// equal context-free prefills of 2,048 and 8,192 rows per rank, less
    /// the attention of those rows, per added row. Eager steps, so padding
    /// does not enter.
    fn row_ms_per_token(&self) -> f64 {
        let (low, high) = (2_048_u32, 8_192_u32);
        let step = |rows: u32| {
            let group = crate::arch::contract::ArchGroupInput {
                batch_tokens: rows,
                prefill_tokens: rows,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(0, rows)],
                decode_kv_lens: Vec::new(),
                total_kv_len: 0,
            };
            let input = UnifiedArchInput {
                groups: vec![group; usize::from(self.ep_size)],
                tokens_per_source_rank: vec![rows; usize::from(self.ep_size)],
                back_pass: None,
                dsa_cp: Vec::new(),
            };
            let batch = normalize_input(
                &input,
                self.ep_size,
                self.verify_width,
                self.max_model_len,
                &[],
            )
            .expect("a uniform prefill step is valid");
            let total = eval_compiled(
                &self.cost_flat,
                self.n_slots,
                &mut Vec::new(),
                &mut Vec::new(),
                None,
                |ev| self.eval_normalized(&batch, ev),
            );
            f64::from(total.m.time_ms) - self.dsa_rank_time_ms(&[(0, rows)], &[], &[])
        };
        ((step(high) - step(low)) / f64::from(high - low)).max(0.0)
    }

    /// The DSA context-parallel facts, `None` unless compiled for it.
    pub(crate) fn dsa_context_parallel(&self) -> Option<DsaCpFacts> {
        self.dsa_cp.as_ref().map(|model| DsaCpFacts {
            copy_layout: model.copy_layout.clone(),
            ranks: self.ep_size,
            layer_scope: self.layer_context_parallel,
        })
    }

    /// One rank's attention time over all 78 layers (21 full-index, 57
    /// IndexShare) for its own `prefill_chunk_pairs`, the context-parallel
    /// `segments` and decodes at `decode_kv_lens` (each the verify width of
    /// rows): what the water-fill split levels. Zero for no work.
    pub(crate) fn dsa_rank_time_ms(
        &self,
        prefill_chunk_pairs: &[(u32, u32)],
        segments: &[(u32, u32)],
        decode_kv_lens: &[u32],
    ) -> f64 {
        let model = self
            .dsa_cp
            .as_ref()
            .expect("dsa_rank_time_ms needs dsa_context_parallel");
        if prefill_chunk_pairs.is_empty() && segments.is_empty() && decode_kv_lens.is_empty() {
            return 0.0;
        }
        let input = attention_with_segments(
            prefill_chunk_pairs,
            segments,
            decode_kv_lens,
            self.verify_width,
        );
        let shared_layers = ep_graph::NUM_LAYERS - NUM_FULL_INDEX_LAYERS;
        f64::from(NUM_FULL_INDEX_LAYERS) * model.probe_full.time_ms(&input)
            + f64::from(shared_layers) * model.probe_shared.time_ms(&input)
    }

    fn eval_normalized(&self, batch: &DpBatch, ev: &mut Evaluator) {
        for &rows in &batch.rows {
            eval_atomic_or_zero(
                &self.embedding,
                ElementwiseKernelInput { num_tokens: rows },
                rows == 0,
                ev,
            );
        }
        if let Some(model) = &self.dsa_cp {
            let none = DsaCpTraffic::default();
            model.broadcast.eval(batch.cp.as_ref().unwrap_or(&none), ev);
        }
        let dense_local = ev.filled();
        for (group, &rows) in batch.groups.iter().zip(&batch.rows) {
            self.dense_attention.eval(&group.attention_input, ev);
            self.dense_ffn.eval_with_post_attn_norm(
                &Glm52DenseFfnLocalWorkletInput { batch_tokens: rows },
                true,
                ev,
            );
        }
        // The context-parallel shape copies the rank-local slots only (it
        // compiles after the shard's, as here).
        let dense_local = dense_local..ev.filled();
        if let Some(shard) = &self.dense_shard {
            shard.eval(&batch.shard_rows, ev);
        }
        if let Some(exchange) = &self.dense_cp {
            eval_cp_shape(exchange, dense_local, batch, ev);
        }
        self.initial_shared.eval(batch, ev);
        self.cycle_full.eval(batch, ev);
        self.cycle_shared.eval(batch, ev);
        for (group, &rows) in batch.groups.iter().zip(&batch.rows) {
            eval_atomic_or_zero(
                &self.final_norm,
                ResidualRmsNormKernelInput { m: rows },
                rows == 0,
                ev,
            );
            // vLLM computes logits outside the graph, on the sampled rows.
            eval_atomic_or_zero(
                &self.lm_head,
                SingleGemmKernelInput {
                    m: group.logits_rows,
                },
                group.logits_rows == 0,
                ev,
            );
        }
        for &step in &batch.hisparse {
            push_rank_step(step, ev);
        }
    }
}

impl IterwiseUnifiedModel for Glm52VllmNvfp4DpAttnDsaMoeModel {
    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.check_unified_input(batch)
    }

    fn dsa_context_parallel(&self) -> Option<DsaCpFacts> {
        Glm52VllmNvfp4DpAttnDsaMoeModel::dsa_context_parallel(self)
    }

    fn dsa_cp_row_ms_per_token(&self) -> f64 {
        Glm52VllmNvfp4DpAttnDsaMoeModel::dsa_cp_row_ms_per_token(self)
    }

    fn dsa_rank_time_ms(
        &self,
        prefill_chunk_pairs: &[(u32, u32)],
        segments: &[(u32, u32)],
        decode_kv_lens: &[u32],
    ) -> f64 {
        Glm52VllmNvfp4DpAttnDsaMoeModel::dsa_rank_time_ms(
            self,
            prefill_chunk_pairs,
            segments,
            decode_kv_lens,
        )
    }

    /// One token's cache, which one rank holds whole: 78 layers of MLA latent
    /// plus index key, with nothing replicated.
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn kv_host_offload(&self) -> Option<KvHostOffload> {
        self.host_offload
    }

    fn gpus_per_replica(&self) -> u16 {
        self.ep_size
    }

    /// One KV partition per engine.
    fn num_attn_dp_groups(&self) -> u16 {
        self.ep_size
    }

    /// Each partition is one GPU's cache.
    fn num_attn_shards(&self) -> u16 {
        1
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.cost_tree().manifest()
    }

    fn eval_iter(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        let batch = self.normalize(batch);
        eval_compiled(&self.cost_flat, self.n_slots, slots, scratch, None, |ev| {
            self.eval_normalized(&batch, ev)
        })
    }

    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        let batch = self.normalize(batch);
        eval_compiled(
            &self.cost_flat,
            self.n_slots,
            slots,
            scratch,
            Some(inputs),
            |ev| self.eval_normalized(&batch, ev),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::contract::ArchGroupInput;
    use crate::arch::glm52_vllm_nvfp4_dsa_moe::{
        indexer_bytes_per_layer_token, mla_bytes_per_layer_token, NUM_LAYERS,
    };
    use crate::timing::routing::RoutingDistribution;
    use std::collections::BTreeSet;
    use std::path::Path;

    // Leaves per rank in each section; the TP/EP graph's counts at TP1, plus
    // the router's top-k select that only this graph runs outside the experts.
    const ATTN_FULL_SLOTS: usize = 29;
    const ATTN_SHARED_SLOTS: usize = 14;
    const DENSE_FFN_SLOTS: usize = 4;
    const ROUTER_SLOTS: usize = 3;
    const SHARED_EXPERT_SLOTS: usize = 3;
    const INPUT_QUANT_SLOTS: usize = 1;
    const FUSED_MOE_SLOTS: usize = 1;
    /// The dispatch gather and the combine scatter.
    const COLLECTIVE_SLOTS: usize = 2;

    fn expected_slot_count(ep_size: u16) -> usize {
        let ep = usize::from(ep_size);
        let sparse = |attention: usize| {
            ep * (attention
                + ROUTER_SLOTS
                + 2 * SHARED_EXPERT_SLOTS
                + INPUT_QUANT_SLOTS
                + FUSED_MOE_SLOTS)
                + COLLECTIVE_SLOTS
        };
        let embedding = ep;
        let dense = ep * (ATTN_FULL_SLOTS + DENSE_FFN_SLOTS);
        let head = 2 * ep;
        embedding
            + dense
            + sparse(ATTN_SHARED_SLOTS)
            + sparse(ATTN_FULL_SLOTS)
            + sparse(ATTN_SHARED_SLOTS)
            + head
    }

    fn model_cfg(stem: &str) -> Glm52ModelCfg {
        Glm52ModelCfg::from_json(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("model/config/{stem}.json")),
        )
        .unwrap()
    }

    fn parallel(ep_size: u16) -> Glm52VllmNvfp4DpAttnParallel {
        Glm52VllmNvfp4DpAttnParallel {
            ep_size,
            nvl_num_gpu: ep_size,
            max_model_len: 131_072,
            gpu_name: "NVIDIA B200".to_string(),
            cudagraph_capture_sizes: Vec::new(),
            expert_exchange: ExpertExchange::MeasuredAllgather,
            dsa_topk_decode: DsaTopkDecode::VllmCuda,
            dsa_context_parallel: false,
            layer_context_parallel: false,
            indexer_shard_min_context: None,
            indexer_shard_candidates: 2_048,
        }
    }

    /// vLLM's default capture grid up to `max`
    /// (`vllm/config/vllm.py` `_set_cudagraph_sizes`).
    fn vllm_capture_sizes(max: u32) -> Vec<u32> {
        [1, 2, 4]
            .into_iter()
            .chain((8..256.min(max + 1)).step_by(8))
            .chain((256..=max).step_by(16))
            .filter(|&size| size <= max)
            .collect()
    }

    // Structure-only tests: the routing law does not change the graph.
    fn demand() -> ExpertDemand {
        ExpertDemand::popularity(&RoutingDistribution::uniform(256), 1)
    }

    fn configs(stem: &str, ep_size: u16) -> Glm52VllmNvfp4DpAttnConfigs {
        build_configs(&model_cfg(stem), &parallel(ep_size), &demand(), false).unwrap()
    }

    fn built(stem: &str, ep_size: u16) -> Glm52VllmNvfp4DpAttnDsaMoeModel {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        build(
            "unified".to_string(),
            resolve_configs(&configs(stem, ep_size)),
            &bridge,
        )
        .unwrap()
    }

    fn group(prefill: &[(u32, u32)], decode: &[u32]) -> ArchGroupInput {
        let prefill_tokens = prefill.iter().map(|&(_, append)| append).sum();
        ArchGroupInput {
            batch_tokens: prefill_tokens + decode.len() as u32,
            prefill_tokens,
            decode_tokens: decode.len() as u32,
            prefill_chunk_pairs: prefill.to_vec(),
            decode_kv_lens: decode.to_vec(),
            total_kv_len: decode.iter().sum(),
        }
    }

    fn input(groups: Vec<ArchGroupInput>) -> UnifiedArchInput {
        UnifiedArchInput {
            tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(),
            groups,
            back_pass: None,
            dsa_cp: Vec::new(),
        }
    }

    /// A verify group: each decode request presents `width` rows.
    fn verify_group(decode: &[u32], width: u32) -> ArchGroupInput {
        let decode_tokens = decode.len() as u32 * width;
        ArchGroupInput {
            batch_tokens: decode_tokens,
            prefill_tokens: 0,
            decode_tokens,
            prefill_chunk_pairs: Vec::new(),
            decode_kv_lens: decode.to_vec(),
            total_kv_len: decode.iter().map(|&kv| kv.saturating_sub(width)).sum(),
        }
    }

    fn built_with(parallel: Glm52VllmNvfp4DpAttnParallel) -> Glm52VllmNvfp4DpAttnDsaMoeModel {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let cfgs = build_configs(&model_cfg("glm52_nvfp4"), &parallel, &demand(), false).unwrap();
        build("unified".to_string(), resolve_configs(&cfgs), &bridge).unwrap()
    }

    /// Catches a verify target that bills a request's `k + 1` rows as `k + 1`
    /// requests, scores only one logit per request, or pads the request count
    /// rather than its rows.
    #[test]
    fn a_verify_step_lowers_each_request_once_with_its_rows() {
        let sizes = vllm_capture_sizes(2_048);
        let batch = normalize_input(
            &input(vec![
                verify_group(&[100, 2_000, 300], 4),
                verify_group(&[50], 4),
                group(&[], &[]),
                verify_group(&[], 4),
            ]),
            4,
            4,
            131_072,
            &sizes,
        )
        .unwrap();
        let busy = &batch.groups[0];
        assert_eq!(busy.batch_tokens, 12);
        assert_eq!(busy.request_count, 3);
        assert_eq!(busy.logits_rows, 12);
        let decode = busy.attention_input.decode.as_ref().unwrap();
        assert_eq!(busy.attention_input.num_new_tokens, 12);
        assert_eq!(decode.batch_size, 3);
        assert_eq!(decode.context_len, 2_000);
        // Twelve rows replay the 16-token graph on every rank.
        assert_eq!(batch.rows, vec![16; 4]);
        assert_eq!(batch.collective_tokens, vec![16; 4]);

        let ragged = |group: ArchGroupInput| {
            normalize_input(&input(vec![group; 4]), 4, 4, 131_072, &sizes).is_err()
        };
        // A decode request must present exactly the verify width ...
        assert!(ragged(group(&[], &[100, 200])));
        // ... at a context that holds it.
        assert!(ragged(verify_group(&[3], 4)));
    }

    /// Catches HiSparse keeping the latent on the GPU, or its copy missing a
    /// rank or landing before a kernel slot.
    #[test]
    fn hisparse_keeps_the_indexer_on_the_gpu_and_bills_one_copy_per_rank() {
        use crate::arch::hisparse::{HisparseConfig, HISPARSE_H2D_IO_KIND};
        let ep_size = 8;
        let model = built("glm52_nvfp4", ep_size)
            .with_hisparse(HisparseConfig::default(), ep_size)
            .unwrap();
        // Only the 21 full-index layers' keys stay per token.
        assert_eq!(model.kv_cache_layout().per_token_bytes(), 21 * 132);
        let offload = model.kv_host_offload().unwrap();
        assert_eq!(offload.host_bytes_per_token, 78 * 576);
        assert_eq!(offload.device_bytes_per_request, 4096 * 44_928);
        assert_eq!(offload.host_bytes_per_partition, 250_000_000_000);
        let slots = model.cost_log_manifest().slots;
        let copies: Vec<_> = slots
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.kind == HISPARSE_H2D_IO_KIND)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(
            copies,
            (expected_slot_count(ep_size)..model.n_slots).collect::<Vec<_>>()
        );
        let mut groups = vec![group(&[], &[]); usize::from(ep_size)];
        groups[0] = group(&[], &[100_000, 2_000]);
        let batch = model.normalize(&input(groups));
        assert_eq!(batch.hisparse.len(), usize::from(ep_size));
        assert_eq!(batch.hisparse[0].offloaded_requests, 1);
        assert!((batch.hisparse[0].misses_per_layer - 0.134 * 2048.0).abs() < 1e-6);
        assert!(built("glm52_nvfp4", ep_size).kv_host_offload().is_none());
    }

    /// Catches the mega MoE leaving a shared expert, a collective or a
    /// per-rank routed kernel beside it, or pricing it at the padded rows
    /// as routed tokens.
    #[test]
    fn mega_moe_replaces_the_exchange_and_both_shared_expert_streams() {
        let ep_size = 8;
        let model = built_with(Glm52VllmNvfp4DpAttnParallel {
            expert_exchange: ExpertExchange::MegaMoe,
            ..parallel(ep_size)
        });
        let ep = usize::from(ep_size);
        let sparse = |attention: usize| ep * (attention + ROUTER_SLOTS + INPUT_QUANT_SLOTS) + 1;
        assert_eq!(
            model.n_slots,
            ep + ep * (ATTN_FULL_SLOTS + DENSE_FFN_SLOTS)
                + sparse(ATTN_SHARED_SLOTS)
                + sparse(ATTN_FULL_SLOTS)
                + sparse(ATTN_SHARED_SLOTS)
                + 2 * ep
        );
        let slots = model.cost_log_manifest().slots;
        assert_eq!(
            slots.iter().filter(|slot| slot.kind == "mega_moe").count(),
            3
        );
        assert!(!slots.iter().any(|slot| slot.name.contains("shared_expert")
            || slot.kind.starts_with("moe_ep_")
            || slot.kind == "nvfp4_fused_moe"));
        // Entered rows: the padded graph size; routed: the real tokens.
        let sizes = vllm_capture_sizes(2_048);
        let batch = normalize_input(
            &input(vec![
                group(&[], &[100; 5]),
                group(&[], &[]),
                group(&[], &[200]),
                group(&[], &[]),
            ]),
            4,
            1,
            131_072,
            &sizes,
        )
        .unwrap();
        let routed: Vec<u32> = batch
            .groups
            .iter()
            .zip(&batch.collective_tokens)
            .map(|(group, &entered)| group.batch_tokens.min(entered))
            .collect();
        let mega = MegaMoeKernelInput::from_rank_rows(&batch.collective_tokens, &routed);
        assert_eq!(
            (mega.num_tokens, mega.group_tokens, mega.min_tokens),
            (8, 6, Some(8))
        );
    }

    /// Catches the fixed-pattern exchange changing the graph rather than only
    /// the collectives' rows, and the decode top-k choice not reaching every
    /// indexer.
    #[test]
    fn exchange_and_topk_options_change_only_their_backends() {
        let fixed = configs_with(Glm52VllmNvfp4DpAttnParallel {
            expert_exchange: ExpertExchange::FixedPattern,
            dsa_topk_decode: DsaTopkDecode::BestOfDeepSelect,
            ..parallel(8)
        });
        assert_eq!(fixed.dispatch.backends, vec!["mnnvl_lamport"]);
        assert_eq!(fixed.combine.backends, vec!["mnnvl_lamport"]);
        assert_eq!(fixed.dispatch.hidden_size.get(), 6144);
        for attention in [
            &fixed.local.dense_full_index_attention,
            &fixed.local.initial_shared_attention,
            &fixed.local.cycle_full_attention,
            &fixed.local.cycle_shared_attention,
        ] {
            assert_eq!(
                attention.index_decode_topk_backends,
                vec!["deep_select", "vllm_cuda"]
            );
        }
        let model = built_with(Glm52VllmNvfp4DpAttnParallel {
            expert_exchange: ExpertExchange::FixedPattern,
            ..parallel(8)
        });
        assert_eq!(model.n_slots, expected_slot_count(8));
        assert!(configs_with(parallel(8)).mega_moe.is_none());
    }

    fn configs_with(parallel: Glm52VllmNvfp4DpAttnParallel) -> Glm52VllmNvfp4DpAttnConfigs {
        build_configs(&model_cfg("glm52_nvfp4"), &parallel, &demand(), false).unwrap()
    }

    #[test]
    fn slot_count_follows_the_rank_count() {
        // GLM-5.3 NVFP4 shares this structure (model/catalog.yaml).
        for ep_size in [4_u16, 8] {
            let model = built("glm52_nvfp4", ep_size);
            assert_eq!(model.n_slots, expected_slot_count(ep_size), "EP{ep_size}");
            assert_eq!(model.cost_log_manifest().slots.len(), model.n_slots);
        }
        assert_eq!(expected_slot_count(4), 510);
    }

    #[test]
    fn layers_reduce_nothing_and_exchange_experts_through_two_collectives() {
        for ep_size in [4_u16, 8] {
            let slots = built("glm52_nvfp4", ep_size).cost_log_manifest().slots;
            for slot in &slots {
                assert!(
                    !slot.kind.starts_with("all_reduce") && !slot.name.contains("allreduce"),
                    "{} ({}) is a TP all-reduce",
                    slot.name,
                    slot.kind
                );
            }
            let kinds = |kind: &str| {
                slots
                    .iter()
                    .filter(|slot| slot.kind == kind)
                    .map(|slot| slot.name.as_str())
                    .collect::<BTreeSet<_>>()
            };
            let sections = [
                "sparse_initial_index_share",
                "sparse_cycle_full_index",
                "sparse_cycle_index_share",
            ];
            assert_eq!(
                kinds("moe_ep_quantized_all_gather"),
                sections
                    .iter()
                    .map(|section| format!("unified.body.{section}.moe.dispatch_ep_all_gather"))
                    .collect::<BTreeSet<_>>()
                    .iter()
                    .map(String::as_str)
                    .collect()
            );
            assert_eq!(kinds("moe_ep_reduce_scatter").len(), sections.len());
            // One routed-expert shard per rank in each sparse section.
            let routed = slots
                .iter()
                .filter(|slot| slot.kind == "nvfp4_fused_moe")
                .count();
            assert_eq!(routed, sections.len() * usize::from(ep_size));
        }
    }

    #[test]
    fn every_rank_runs_whole_attention_and_head_and_a_slice_of_experts() {
        for ep_size in [4_u16, 8] {
            let cfgs = configs("glm52_nvfp4", ep_size);
            let resolved = resolve_configs(&cfgs);
            for attention in [
                &resolved.local.dense_full_index_attention,
                &resolved.local.initial_shared_attention,
                &resolved.local.cycle_full_attention,
                &resolved.local.cycle_shared_attention,
            ] {
                assert_eq!(attention.main_rope.num_heads, 64);
            }
            assert_eq!(cfgs.local.dense_ffn.tp_size, 1);
            assert_eq!(cfgs.local.shared_expert.tp_size, 1);
            assert_eq!(cfgs.local.lm_head.n.get(), 154_880);
            assert!(cfgs.local.sparse_router.include_router_select);
            assert!(cfgs.local.nvfp4_moe.is_empty());
            assert_eq!(resolved.routed_experts.len(), usize::from(ep_size));
            for (position, rank) in resolved.routed_experts.iter().enumerate() {
                assert_eq!(rank.experts_per_device.get(), 256 / u32::from(ep_size));
                assert_eq!(rank.intermediate_per_rank.get(), 2_048);
                assert_eq!(rank.raw_cfg.folded_rank_position, position as u32);
                assert_eq!(
                    rank.fused_moe.backends,
                    vec!["flashinfer_trtllm_routed_sm100"]
                );
            }
            assert_eq!(cfgs.dispatch.num_gpus, u32::from(ep_size));
            assert_eq!(cfgs.dispatch.top_k.get(), 8);
            assert_eq!(cfgs.dispatch.activation_dtype, DType::Nvfp4E2m1);
            assert_eq!(cfgs.dispatch.max_total_tokens, 8_192 * u32::from(ep_size));
            assert_eq!(cfgs.combine.num_gpus, u32::from(ep_size));
            assert_eq!(cfgs.combine.dtype, DType::Bf16);
            assert_eq!(cfgs.combine.max_total_tokens, 8_192 * u32::from(ep_size));
        }
    }

    #[test]
    fn each_rank_holds_whole_tokens_of_kv_in_its_own_partition() {
        // Every layer's 576 B latent; the 21 full-index layers' 132 B key.
        assert_eq!(
            (mla_bytes_per_layer_token(), indexer_bytes_per_layer_token()),
            (576, 132)
        );
        for ep_size in [4_u16, 8] {
            let model = built("glm52_nvfp4", ep_size);
            let bytes_per_token = model.kv_cache_layout().per_token_bytes();
            assert_eq!(bytes_per_token, u64::from(NUM_LAYERS) * 576 + 21 * 132);
            assert_eq!(bytes_per_token, 47_700);
            assert_eq!(model.gpus_per_replica(), ep_size);
            assert_eq!(model.num_attn_dp_groups(), ep_size);
            assert_eq!(model.num_attn_shards(), 1);
            // The chunked-prefill worker sizes each partition as
            // attn_kv_bytes * num_attn_shards / bytes per token.
            let attn_kv_bytes: u64 = 45_140_539_392;
            let per_partition =
                attn_kv_bytes * u64::from(model.num_attn_shards()) / bytes_per_token;
            assert_eq!(per_partition, 946_342);
        }
    }

    #[test]
    fn location_map_matches_every_unique_noncommunication_manifest_location() {
        let map_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("model/work/location_maps/glm52_vllm_nvfp4_dp_attn_dsa_moe_unified.json");
        let map: serde_json::Value =
            serde_json::from_slice(&std::fs::read(map_path).unwrap()).unwrap();
        assert_eq!(map["arch_types"], serde_json::json!([ARCH_KIND]));
        let mapped: BTreeSet<String> = map["locations"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row["location"].as_str().unwrap().to_string())
            .collect();
        for ep_size in [4_u16, 8] {
            let locations: BTreeSet<String> = built("glm52_nvfp4", ep_size)
                .cost_log_manifest()
                .slots
                .into_iter()
                .filter(|slot| !slot.kind.starts_with("moe_ep_"))
                .map(|slot| slot.name)
                .collect();
            // The TP/EP graph's 114 locations plus the three routers' select.
            assert_eq!(locations.len(), 117);
            assert_eq!(mapped, locations);
        }
    }

    #[test]
    fn idle_ranks_join_the_exchange_with_one_dummy_token() {
        let busy = normalize_input(
            &input(vec![
                group(&[(0, 4_096)], &[]),
                group(&[], &[]),
                group(&[(1_024, 2_048)], &[512, 900]),
                group(&[], &[]),
            ]),
            4,
            1,
            131_072,
            &[],
        )
        .unwrap();
        assert_eq!(busy.collective_tokens, vec![4_096, 1, 2_050, 1]);
        assert_eq!(busy.rows, vec![4_096, 0, 2_050, 0]);
        assert_eq!(busy.gathered_tokens, 6_148);
        assert_eq!(busy.groups[2].batch_tokens, 2_050);

        let idle = normalize_input(&input(vec![group(&[], &[]); 4]), 4, 1, 131_072, &[]).unwrap();
        assert_eq!(idle.collective_tokens, vec![0; 4]);
        assert_eq!(idle.gathered_tokens, 0);
    }

    #[test]
    fn graph_steps_pad_every_rank_to_the_busiest_ranks_graph() {
        let sizes = vllm_capture_sizes(2_048);
        assert_eq!(sizes.len(), 147);
        assert_eq!(sizes[..5], [1, 2, 4, 8, 16]);
        assert_eq!(sizes.last(), Some(&2_048));
        let step = |groups: Vec<ArchGroupInput>| {
            normalize_input(&input(groups), 4, 1, 131_072, &sizes).unwrap()
        };

        // One 1000-token prompt: the busy rank's graph is 1008, and the three
        // idle ranks' dummy batches pad to it too.
        let one = step(vec![
            group(&[(0, 1_000)], &[]),
            group(&[], &[]),
            group(&[], &[]),
            group(&[], &[]),
        ]);
        assert_eq!(one.rows, vec![1_008; 4]);
        assert_eq!(one.collective_tokens, vec![1_008; 4]);
        assert_eq!(one.gathered_tokens, 4_032);
        assert_eq!(one.groups[0].batch_tokens, 1_000);
        assert_eq!(one.groups[1].batch_tokens, 0);

        // Small decode batches pad to the busiest rank's bucket.
        let decode = step(vec![
            group(&[], &[100, 200, 300]),
            group(&[], &[400]),
            group(&[], &[]),
            group(&[], &[50; 9]),
        ]);
        assert_eq!(decode.rows, vec![16; 4]);
        assert_eq!(decode.gathered_tokens, 64);

        // The largest captured size itself still replays a graph.
        let edge = step(vec![
            group(&[(0, 2_048)], &[]),
            group(&[(0, 8)], &[]),
            group(&[], &[]),
            group(&[], &[]),
        ]);
        assert_eq!(edge.collective_tokens, vec![2_048; 4]);

        // Past the largest graph the busy rank runs eager, so every rank does
        // and the counts stay ragged.
        let eager = step(vec![
            group(&[(0, 2_049)], &[]),
            group(&[(0, 8)], &[]),
            group(&[], &[]),
            group(&[], &[]),
        ]);
        assert_eq!(eager.rows, vec![2_049, 8, 0, 0]);
        assert_eq!(eager.collective_tokens, vec![2_049, 8, 1, 1]);
        assert_eq!(eager.gathered_tokens, 2_059);

        let idle = step(vec![group(&[], &[]); 4]);
        assert_eq!(idle.rows, vec![0; 4]);
        assert_eq!(idle.gathered_tokens, 0);
    }

    #[test]
    fn input_needs_one_consistent_group_per_rank() {
        let model = built("glm52_nvfp4", 4);
        let four = input(vec![group(&[(0, 8)], &[]); 4]);
        assert!(model.check_input(&four).is_ok());
        assert!(model
            .check_input(&input(vec![group(&[(0, 8)], &[]); 1]))
            .is_err());
        let mut skewed = four.clone();
        skewed.tokens_per_source_rank = vec![8, 8, 8, 9];
        assert!(model.check_input(&skewed).is_err());
        let too_long = input(vec![group(&[(131_000, 4_096)], &[]); 4]);
        assert!(model.check_input(&too_long).is_err());
    }

    #[test]
    fn an_idle_iteration_fills_every_slot_with_zero() {
        let model = built("glm52_nvfp4", 8);
        let mut slots = Vec::new();
        let mut scratch = Vec::new();
        let mut inputs = Vec::new();
        let total = model.eval_iter_with_inputs(
            &input(vec![group(&[], &[]); 8]),
            &mut slots,
            &mut scratch,
            &mut inputs,
        );
        assert_eq!(slots.len(), model.n_slots);
        assert_eq!(inputs.len(), model.n_slots);
        assert_eq!(total.m.time_ms, 0.0);
    }

    #[test]
    fn invalid_groups_fail_closed() {
        let model = model_cfg("glm52_nvfp4");
        for (ep_size, nvl) in [(1_u16, 1_u16), (3, 3), (16, 16), (4, 8), (8, 4)] {
            let mut p = parallel(ep_size);
            p.nvl_num_gpu = nvl;
            assert!(build_configs(&model, &p, &demand(), false).is_err());
        }
        let mut too_long = parallel(4);
        too_long.max_model_len = CHECKPOINT_MAX_CONTEXT + 1;
        assert!(build_configs(&model, &too_long, &demand(), false).is_err());
        assert!(build_configs(&model, &parallel(4), &demand(), true).is_err());
        for sizes in [vec![0, 8], vec![16, 8], vec![8, 8]] {
            let mut p = parallel(4);
            p.cudagraph_capture_sizes = sizes;
            assert!(build_configs(&model, &p, &demand(), false).is_err());
        }
    }

    fn built_cp(context_parallel: bool, layer: bool) -> Glm52VllmNvfp4DpAttnDsaMoeModel {
        let mut parallel = parallel(8);
        parallel.dsa_context_parallel = context_parallel;
        parallel.layer_context_parallel = layer;
        built_with(parallel)
    }

    fn segment(rank: u16, prefix: u32, tokens: u32) -> crate::arch::contract::DsaCpSegment {
        crate::arch::contract::DsaCpSegment {
            rank,
            prefix,
            tokens,
        }
    }

    #[test]
    fn the_context_parallel_shape_adds_only_its_copy_and_comm_leaves() {
        let off = built_cp(false, false);
        let on = built_cp(true, true);
        assert_eq!(
            serde_json::to_string(&off.cost_log_manifest()).unwrap(),
            serde_json::to_string(&built_with(parallel(8)).cost_log_manifest()).unwrap()
        );
        assert!(off.dsa_context_parallel().is_none());
        // Per layer section: a second copy of the rank leaves and 3 or 4
        // collectives (the IndexShare layers all-gather no index key); one
        // broadcast for the model.
        let ranks = 8;
        let rest = ROUTER_SLOTS + SHARED_EXPERT_SLOTS + INPUT_QUANT_SLOTS;
        let extra = ranks * (ATTN_FULL_SLOTS + DENSE_FFN_SLOTS)
            + 4
            + ranks * (ATTN_SHARED_SLOTS + rest)
            + 3
            + ranks * (ATTN_FULL_SLOTS + rest)
            + 4
            + ranks * (ATTN_SHARED_SLOTS + rest)
            + 3
            + 1;
        assert_eq!(on.n_slots, off.n_slots + extra);
        let kinds: Vec<String> = on
            .cost_log_manifest()
            .slots
            .into_iter()
            .filter(|slot| slot.name.contains("dsa_cp_"))
            .map(|slot| format!("{} {}", slot.name.rsplit('.').next().unwrap(), slot.kind))
            .collect();
        assert_eq!(kinds.len(), 4 + 3 + 4 + 3 + 1);
        assert_eq!(kinds[0], "dsa_cp_prefix_broadcast nccl_broadcast");
        // A peer copies the whole cache: every layer is DSA.
        let facts = on.dsa_context_parallel().unwrap();
        assert_eq!(facts.ranks, 8);
        assert!(facts.layer_scope);
        assert_eq!(facts.copy_layout.per_token_bytes(), 47_700);
        // Without a chunk the context-parallel shape costs nothing and every
        // slot is filled.
        let batch = input(vec![group(&[(0, 512)], &[4096]); 8]);
        let (mut slots, mut scratch) = (Vec::new(), Vec::new());
        let a = on.eval_iter(&batch, &mut slots, &mut scratch);
        let b = off.eval_iter(&batch, &mut Vec::new(), &mut Vec::new());
        assert_eq!(a.m.time_ms, b.m.time_ms);
    }

    #[test]
    fn a_context_parallel_chunk_moves_its_attention_and_totals_its_traffic() {
        let mut groups = vec![group(&[], &[]); 8];
        groups[1] = group(&[(8192, 4096), (0, 64)], &[]);
        groups[2] = group(&[], &[5000]);
        let mut batch = input(groups);
        let segments = vec![
            segment(0, 8192, 1000),
            segment(1, 9192, 1000),
            segment(2, 10192, 1000),
            segment(3, 11192, 1096),
        ];
        let chunk = DsaCpChunk {
            owner: 1,
            pair_index: 0,
            segments,
            broadcast_prefix_tokens: 8192,
            scope: DsaCpScope::Dsa,
        };
        let plain = normalize_input(&batch, 8, 1, 131_072, &[]).unwrap();
        batch.dsa_cp = vec![chunk.clone()];
        let cp = normalize_input(&batch, 8, 1, 131_072, &[]).unwrap();
        // Rows stay with the owner.
        assert_eq!(cp.rows, plain.rows);
        assert_eq!(cp.collective_tokens, plain.collective_tokens);
        // Attention: the owner keeps its short chunk and its own segment.
        let pairs = |rank: usize| {
            cp.groups[rank]
                .attention_input
                .prefill_query_cache_pairs
                .clone()
        };
        assert_eq!(pairs(1), vec![(64, 64), (1000, 10_192)]);
        assert_eq!(pairs(0), vec![(1000, 9192)]);
        assert_eq!(pairs(2), vec![(1000, 11_192)]);
        assert!(cp.groups[2].attention_input.decode.is_some());
        assert_eq!(pairs(3), vec![(1096, 12_288)]);
        assert_eq!(cp.groups[3].attention_input.num_new_tokens, 1096);
        let traffic = cp.cp.as_ref().unwrap();
        assert_eq!(
            traffic.owner_peer_rows,
            vec![(1, vec![1000, 1000, 1096, 0, 0, 0, 0])]
        );
        assert_eq!(
            traffic.latent_rows,
            vec![1000, 1000, 1000, 1096, 0, 0, 0, 0]
        );
        assert_eq!(traffic.indexer_rows, traffic.latent_rows);
        assert!(plain.cp.is_none());

        // Whole-layer scope: the rows follow the segments, no hidden rows move.
        batch.dsa_cp[0].scope = DsaCpScope::Layer;
        let layer = normalize_input(&batch, 8, 1, 131_072, &[]).unwrap();
        let tokens: Vec<u32> = layer
            .groups
            .iter()
            .map(|group| group.batch_tokens)
            .collect();
        assert_eq!(tokens, vec![1000, 1064, 1001, 1096, 0, 0, 0, 0]);
        assert_eq!(layer.groups[1].logits_rows, 2);
        assert!(layer.cp.as_ref().unwrap().owner_peer_rows.is_empty());

        // The model fills every slot either way, and rejects a layer chunk
        // without the layer shape.
        let on = built_cp(true, true);
        let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        on.eval_iter_with_inputs(&batch, &mut slots, &mut scratch, &mut inputs);
        assert_eq!(inputs.len(), on.n_slots);
        assert!(built_cp(true, false).check_input(&batch).is_err());
        assert!(built_cp(false, false).check_input(&batch).is_err());

        // Segments must tile the chunk.
        let mut gap = chunk.clone();
        gap.segments[1].prefix += 1;
        batch.dsa_cp = vec![gap];
        assert!(normalize_input(&batch, 8, 1, 131_072, &[]).is_err());
        let mut short = chunk.clone();
        short.segments.pop();
        batch.dsa_cp = vec![short];
        assert!(normalize_input(&batch, 8, 1, 131_072, &[]).is_err());
        let mut missing = chunk;
        missing.pair_index = 2;
        batch.dsa_cp = vec![missing];
        assert!(normalize_input(&batch, 8, 1, 131_072, &[]).is_err());
    }

    #[test]
    fn a_long_prefix_chunk_shards_its_indexer_over_every_rank() {
        let mut groups = vec![group(&[], &[]); 8];
        groups[1] = group(&[(100_000, 2_048), (0, 4_000)], &[]);
        groups[2] = group(&[(30_000, 4_096)], &[]);
        let batch = input(groups);
        let mut normalized = normalize_input(&batch, 8, 1, 131_072, &[]).unwrap();
        let rows = shard_indexer(&mut normalized.groups, 32_768, 2_048);
        // Only the 100k-prefix chunk qualifies (the 30k one is below the
        // threshold and under 7x its append).
        assert_eq!(rows, vec![0, 2_048, 0, 0, 0, 0, 0, 0]);
        let shard = (2_048, 102_048_u32.div_ceil(8));
        for (rank, group) in normalized.groups.iter().enumerate() {
            let pairs = group.attention_input.indexer_logits_pairs.clone().unwrap();
            assert!(pairs.contains(&shard), "rank {rank}");
            // The sparse MLA still sees the rank's own chunks only.
            assert_eq!(
                group.attention_input.prefill_query_cache_pairs.len(),
                [0, 2, 1, 0, 0, 0, 0, 0][rank]
            );
        }
        let owner = normalized.groups[1]
            .attention_input
            .indexer_logits_pairs
            .clone()
            .unwrap();
        assert_eq!(owner, vec![(2_048, 8 * 2_048), (4_000, 4_000), shard]);
        // The model compiles two exchange leaves per full-index section.
        let mut parallel = parallel(8);
        parallel.indexer_shard_min_context = Some(32_768);
        let sharded = built_with(parallel);
        let plain = built_with(super::tests::parallel(8));
        // Dense and full-index cycle sections (IndexShare layers have none).
        assert_eq!(sharded.n_slots, plain.n_slots + 2 * 2);
        let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
        sharded.eval_iter_with_inputs(&batch, &mut slots, &mut scratch, &mut inputs);
        assert_eq!(inputs.len(), sharded.n_slots);
    }

    #[test]
    fn the_sharded_indexer_and_layer_context_parallelism_coexist() {
        let mut both = parallel(8);
        both.indexer_shard_min_context = Some(32_768);
        both.dsa_context_parallel = true;
        both.layer_context_parallel = true;
        let model = built_with(both);
        let eval = |batch: &UnifiedArchInput| {
            let (mut slots, mut scratch, mut inputs) = (Vec::new(), Vec::new(), Vec::new());
            let out = model.eval_iter_with_inputs(batch, &mut slots, &mut scratch, &mut inputs);
            // Every compiled slot is filled once, in order.
            assert_eq!(inputs.len(), model.n_slots);
            let _ = out;
        };
        // A step without a context-parallel chunk shards its long indexer.
        let mut groups = vec![group(&[], &[]); 8];
        groups[1] = group(&[(100_000, 2_048)], &[]);
        eval(&input(groups.clone()));
        // A context-parallel step keeps every indexer unsharded.
        groups[1] = group(&[(8192, 4096)], &[]);
        let mut batch = input(groups);
        batch.dsa_cp = vec![DsaCpChunk {
            owner: 1,
            pair_index: 0,
            segments: vec![
                segment(0, 8192, 1000),
                segment(1, 9192, 1000),
                segment(2, 10192, 1000),
                segment(3, 11192, 1096),
            ],
            broadcast_prefix_tokens: 8192,
            scope: DsaCpScope::Layer,
        }];
        assert!(model.normalize(&batch).shard_rows.iter().all(|&rows| rows == 0));
        eval(&batch);
    }
}
