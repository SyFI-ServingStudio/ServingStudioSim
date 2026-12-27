//! GLM-5.3-Flash (FP8 block or NVFP4, [`Glm53FlashQuant`]) on B200 under vLLM
//! data-parallel attention with expert-parallel MoE (`--data-parallel-size N
//! --enable-expert-parallel`, TP 1). Paths below are in the vLLM fork.
//!
//! Every DP rank is its own `EngineCore` with its own scheduler and KV cache
//! (`v1/engine/core.py` `DPEngineCoreProc`), so a request lives on one rank:
//! all 64 KDA and 64 MLA heads, the full dense FFN, shared expert, embedding
//! and lm_head run rank-locally on that rank's tokens, with no collective at
//! TP 1. The routed experts are split over the N ranks (288 / N each).
//!
//! An MoE layer follows vLLM's `allgather_reducescatter` backend with the
//! TRT-LLM FP8 block monolithic experts (`MoEPrepareAndFinalizeNaiveDPEPMonolithic`,
//! `prepare_finalize/naive_dp_ep.py`):
//!
//! ```text
//! per rank   gate x2 (local)   shared expert (local, T_r > 256)   fp8 quant (local)
//! group      all_gatherv [fp8 activations, fp32 router logits, fp32 scales]
//! per rank   trtllm_fp8_block_scale_moe over every gathered token (routing inside)
//! group      reduce_scatterv of the bf16 expert output
//! per rank   shared + routed add
//! ```
//!
//! The collectives carry the exact ragged per-rank token counts: an
//! iteration with a prefill-sized rank runs eager, and eager DP keeps the real
//! counts (`v1/worker/gpu/dp_utils.py`). Only when every rank's batch fits a
//! captured CUDA graph does each rank pad to the common graph size. A rank
//! with nothing scheduled still runs `execute_dummy_batch` (one decode token)
//! so the collectives can complete; it is costed that way.
//!
//! Ranks synchronise at each MoE collective, so each sublayer section between
//! them is a `Max` over ranks. The rank-local sections of the dense layers
//! fold into the same per-sublayer `Max`, a slight over-estimate of the true
//! max-of-sums between collectives when ranks are unevenly loaded.
//!
//! The NVFP4 checkpoint (`glm53_flash_vllm_nvfp4_dp_attn_ep_moe`) takes the
//! modular TRT-LLM NVFP4 experts instead: the monolithic kernel declines a
//! DP + EP config (`experts/trtllm_nvfp4_moe.py:476-481`), so vLLM's grouped
//! top-k selects the experts on each rank first (`moe_runner.py:620-633`),
//! the local tokens are NVFP4-quantized, one all-gatherv carries the packed
//! activations, block scales, top-k weights and IDs
//! (`prepare_finalize/naive_dp_ep.py:112-185`, `moe_ep_quantized_all_gather`),
//! and `trtllm_fp4_block_scale_routed_moe` runs with the routing precomputed.
//! The combine is the same bf16 reduce-scatterv.
//!
//! At or below 256 local tokens vLLM runs the shared expert on an aux stream,
//! launched before the gate and joined after the combine. An MoE layer is
//! priced as
//!
//! ```text
//! Max_ranks[attention, FFN boundary, main-stream shared (T_r > 256)]
//! Parallel{moe_shared_overlap}[
//!     Max_ranks[gate, top-k select, dispatch quant] + dispatch + Max_EP[experts] + combine,
//!     Max_ranks[aux-stream shared (T_r <= 256)]]
//! Max_ranks[gate, top-k select, dispatch quant] + dispatch + Max_EP[experts] + combine
//! Max_ranks[shared + routed add]
//! ```
//!
//! The routed chain is compiled twice: the copy inside the `Parallel` when any
//! rank runs the aux stream this step, the bare copy otherwise, the other
//! zeroed. The gate, select and quant sit in their own `Max` over ranks
//! between the attention `Max` and the dispatch, the same over-estimate as
//! above on an unevenly loaded step.
//!
//! # Options for the DFlash2 ladder ([`Glm53FlashDpAttnEpParallel`])
//!
//! The defaults are vLLM's layout above. The rest are designs the simulator
//! prices from measured leaves:
//!
//! - `expert_exchange: FixedPattern`: the NVFP4 exchange as the fixed-pattern
//!   MNNVL all-gather + reduce-scatter ([`FixedExpertExchange`], rows at the EP size).
//! - `expert_exchange: MegaMoe`: DeepGEMM's `nvfp4_mega_moe` (vLLM's
//!   `MEGA_MOE_NVFP4` experts, NVFP4 checkpoint): one launch per rank does the
//!   dispatch, the routed experts, the combine and the bf16 shared expert, so
//!   the expert sections are
//!
//!   ```text
//!   Max_ranks[gate, top-k select, NVFP4 input staging] + mega MoE(n_max, T)
//!   ```
//!
//!   priced at the busiest rank's rows and the group's total (the kernel
//!   waits for every rank inside). No shared expert runs outside it, on either
//!   stream, and its output is routed + shared already, so the boundary after
//!   the layer is the plain fused mHC post/pre (one block output; no add).
//!   The input staging (`prepare_megamoe_nvfp4_inputs`: per-token NVFP4
//!   quant, top-k repack, bf16 shared-expert copy) is priced as the NVFP4
//!   dispatch quant. An engine loads one weight layout at startup, so this is
//!   a deployment choice, never a per-shape best-of.
//! - `kda_tp_gpus = b > 1`: the KDA layers only run tensor-parallel over
//!   groups of `b` ranks. Every rank still owns its requests (scheduler, KV
//!   cache, DSA layers, FFN and MoE stay rank-local); each KDA layer
//!   all-gathers its group's inputs, runs the group's rows with `64 / b` heads
//!   per rank, and reduce-scatters the output back to the owners
//!   ([`GroupGatherScatter`]: per leg the faster of the fixed-pattern MNNVL
//!   rows and grouped NCCL one-root broadcasts / reduces, measured at `b`
//!   GPUs). Each owner keeps its requests' whole KDA state.
//! - `mhc_fused_saving_us`, `moe_combine_add_in_mhc_post`, `moe_input_copy`,
//!   `router_gate_once`, `moe_shared_overlap`: see their field docs.
//!
//! A speculative target ([`Glm53FlashVllmConfigs`] KDA `decode_query_len` and
//! DSA `decode_next_n` = `k + 1`) presents `k + 1` query rows per decode
//! request; [`Glm53FlashDpAttnEpModel::compile_root`] and `eval_into` let the
//! DFlash2 verify model compile it beside its draft.

use anyhow::Result;

use crate::arch::contract::{
    DsaCpChunk, DsaCpFacts, DsaCpScope, IterwiseUnifiedModel, UnifiedArchInput,
};
use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::{
    self as tp_arch, atomic, attention_inputs, graph_padded_tokens, push, replays_full_graph,
    AttnKind, Boundary, FfnKind, Glm53FlashLayerGroup, Glm53FlashModelCfg, Glm53FlashQuant,
    Glm53FlashVllmConfigs, Glm53FlashVllmParallel, ACTIVATION_DTYPE, SHARED_EXPERTS_STREAM_OVERLAP,
    SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD,
};
use crate::arch::kv_layout::KvCacheLayout;
use crate::arch::weight_layout::WeightLayout;
use crate::op::comm::{
    indexer_entries, DsaCpExchangeConfig, DsaCpLayerExchange, DsaCpPrefixBroadcast, DsaCpTraffic,
    FixedExpertExchange, FixedExpertExchangeConfig, GroupGatherScatter, GroupGatherScatterConfig,
    KdaCpExchangeConfig, KdaCpLayerExchange, KdaCpTraffic,
};
use crate::op::mhc::{MhcTerminalPostConfig, MhcTerminalPostInput, MhcTerminalPostOp};
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::expert_placement::SlotPlacement;
use crate::timing::kernels::mega_moe::profiled_ep_size;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, KdaChunkPrefillKernel,
    KdaChunkPrefillKernelInput, MegaMoeKernel,
    MegaMoeKernelConfig, MegaMoeKernelInput,
    MhcFusedPostPreRmsNormKernel, MhcFusedSumKernelConfig, MhcFusedSumPostPreRmsNormKernel,
    MhcPreRmsNormKernel, MhcRmsNormKernelInput, MoeEpAllGatherKernel, MoeEpAllGatherKernelConfig,
    MoeEpCollectiveKernelInput, MoeEpQuantizedAllGatherKernel, MoeEpQuantizedAllGatherKernelConfig,
    MoeEpReduceScatterKernel, MoeEpReduceScatterKernelConfig, Nvfp4FusedMoeKernel,
    Nvfp4FusedMoeKernelInput, RmsNormKernel, RmsNormKernelInput, SingleGemmKernel,
    SingleGemmKernelInput,
};
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, CoverageFlags, Evaluator,
    FlatCostNode, LeafMetrics, PerfApiBridge, SlotInput,
};
use crate::worklet::{
    Glm53ActivationQuant, Glm53DsaAttnLocalWorklet, Glm53DsaAttnLocalWorkletInput,
    Glm53KdaAttnLocalWorklet, Glm53KdaAttnLocalWorkletConfig, Glm53KdaAttnLocalWorkletInput,
    Glm53KdaAttnLocalWorkletResolved, Glm53MlpLocalWorklet, Glm53MlpLocalWorkletInput,
    Glm53MoeRouterLocalWorklet, Glm53MoeRouterLocalWorkletInput, Glm53RoutedMoeLocalWorklet,
    Glm53RoutedMoeLocalWorkletConfig, Glm53RoutedMoeLocalWorkletResolved,
};

const ARCH_KIND: &str = "glm53_flash_vllm_fp8_dp_attn_ep_moe";
const COLLECTIVE_BACKENDS: &[&str] = &["vllm_pynccl"];
/// The NVFP4 modular experts take the routing chosen before the dispatch.
const NVFP4_ROUTED_MOE_BACKENDS: &[&str] = &["flashinfer_trtllm_routed_sm100"];
const ROUTER_SELECT_BACKENDS: &[&str] = &["triton"];
/// vLLM's DeepGEMM `nvfp4_mega_moe` (`expert_exchange: MegaMoe`).
const MEGA_MOE_BACKENDS: &[&str] = &["deepgemm_nvfp4_sm100"];
/// vLLM's after-MoE boundary with the shared + routed add read by the post
/// kernel (`moe_combine_add_in_mhc_post`).
const MHC_POST_ADDEND_BACKENDS: &[&str] = &["vllm_tilelang_post_addend"];
/// vLLM V1's default `max_num_batched_tokens` for chunked prefill: one rank's
/// scheduler budget, the default top of the collectives' and the mega MoE's
/// profiled token grids ([`Glm53FlashDpAttnEpParallel::rank_token_budget`]).
pub const RANK_TOKEN_BUDGET: u32 = 8192;

/// Deployment layout: `dp_size` engine cores, one GPU each, forming one EP group.
#[derive(Clone, Debug)]
pub struct Glm53FlashDpAttnEpParallel {
    pub dp_size: u16,
    pub max_model_len: u32,
    pub gpu_name: String,
    /// vLLM `--cudagraph-capture-sizes`; empty runs eager (no padding).
    pub cudagraph_capture_sizes: Vec<u32>,
    pub kernel_path: tp_arch::Glm53FlashKernelPath,
    pub expert_exchange: ExpertExchange,
    /// KDA-only attention TP group size (module doc); 1 is plain DP attention.
    pub kda_tp_gpus: u16,
    /// Most tokens one rank runs in a step: the top of the per-rank token
    /// grids of the exchange, the mega MoE and the KDA group gather. A larger
    /// step is priced at this edge (2026-11-28: a DP prefill rank at 16,384
    /// tokens priced at the 8,192-token mega MoE row), so it must cover the
    /// worker's `max_batch_tokens`. [`RANK_TOKEN_BUDGET`] by default.
    pub rank_token_budget: u32,
    /// KDA `f_b` / `g_b` as one batched GEMM (worklet
    /// `Glm53KdaAttnLocalWorkletConfig::merge_gate_b`).
    pub kda_gate_b_merged: bool,
    /// What-if: every fused mHC post/pre boundary (all but layer 0's pre and
    /// the terminal post) costs vLLM's row less this many us (the leaf keeps
    /// its per-row part and is flagged extrapolated). `None` is vLLM's rows.
    pub mhc_fused_saving_us: Option<f64>,
    /// Compute the router gate once per MoE layer (the fork since #55736)
    /// instead of twice (the 2026-09 alignment capture's line).
    pub router_gate_once: bool,
    /// Price the scale transpose between the FP8 dispatch and each EP rank's
    /// fused MoE (`moe.routed_scale_transpose`; vLLM 3f667d7eb, the 2026-09
    /// capture). Later versions quantize straight into the transposed layout
    /// and the NVFP4 path has none; `false` drops the leaf.
    pub moe_input_copy: bool,
    /// Fold the MoE block's shared + routed add into the next mHC post
    /// (`MHC_POST_ADDEND_BACKENDS`): the boundary after each MoE layer and the
    /// last layer's post take the sum kind, and `combine_glue` is not billed.
    pub moe_combine_add_in_mhc_post: bool,
    /// `Parallel{overlap}` of the aux-stream shared expert (local rows <=
    /// 256) against the main-stream chain it runs beside: router, dispatch
    /// quant, dispatch, routed experts and combine. A step on which no rank
    /// runs the aux stream prices that chain alone, with no overlap factor.
    /// Each kernel set states its own ([`Glm53FlashDflash2Kernels`]);
    /// `SHARED_EXPERTS_STREAM_OVERLAP` (the TP arch's) by default.
    ///
    /// [`Glm53FlashDflash2Kernels`]: crate::arch::glm53_flash_vllm_nvfp4_dflash2::Glm53FlashDflash2Kernels
    pub moe_shared_overlap: f32,
    /// Compile the DSA context-parallel shape ([`DsaCpChunk`]): each DSA
    /// layer can run a long chunk's DSA over every rank between a hidden
    /// scatter and the KV all-gathers and output gather, after the owner's
    /// prefix broadcast (`op::comm::dsa_cp_exchange`). Off compiles nothing
    /// new.
    pub dsa_context_parallel: bool,
    /// Also compile the whole-layer context-parallel shape
    /// ([`DsaCpScope::Layer`]): each KDA layer runs a chunk's segments on
    /// their ranks at every head ([`KdaCpSegments`]), then the state
    /// exchange and the final state's return (`op::comm::kda_cp_exchange`).
    /// Needs `dsa_context_parallel`; off compiles nothing new.
    pub layer_context_parallel: bool,
}

impl Glm53FlashDpAttnEpParallel {
    /// vLLM's layout (module doc), every option off.
    pub fn new(
        dp_size: u16,
        max_model_len: u32,
        gpu_name: String,
        cudagraph_capture_sizes: Vec<u32>,
        kernel_path: tp_arch::Glm53FlashKernelPath,
    ) -> Self {
        Self {
            dp_size,
            max_model_len,
            gpu_name,
            cudagraph_capture_sizes,
            kernel_path,
            expert_exchange: ExpertExchange::MeasuredAllgather,
            kda_tp_gpus: 1,
            rank_token_budget: RANK_TOKEN_BUDGET,
            kda_gate_b_merged: false,
            mhc_fused_saving_us: None,
            router_gate_once: false,
            moe_input_copy: true,
            moe_combine_add_in_mhc_post: false,
            moe_shared_overlap: SHARED_EXPERTS_STREAM_OVERLAP,
            dsa_context_parallel: false,
            layer_context_parallel: false,
        }
    }
}

pub use crate::arch::expert_exchange::{ExpertExchange, EXPERT_EXCHANGES};

#[derive(Clone, Debug)]
pub struct Glm53FlashDpAttnEpConfigs {
    /// Every rank-local sublayer at TP 1 (64 KDA/MLA heads, full dense FFN,
    /// shared expert and vocab). Its `routed` and `all_reduce` are unused.
    /// Under `kda_tp_gpus > 1` its KDA config is the group's (heads split).
    pub local: Glm53FlashVllmConfigs,
    /// The TP1 KDA config: the RecoverSSM commit and the KV layout are priced
    /// per owner rank from it.
    pub kda_tp1: Glm53KdaAttnLocalWorkletConfig,
    pub parallel: Glm53FlashDpAttnEpParallel,
    /// One per EP rank, ranked by routed workload.
    pub routed: Vec<Glm53RoutedMoeLocalWorkletConfig>,
    pub dispatch: Glm53FlashDispatchConfig,
    /// vLLM's grouped top-k ahead of an NVFP4 dispatch: fp32 logits and bias
    /// in, top-k IDs and weights out. FP8 routes inside the fused MoE.
    pub router_select: Option<ElementwiseKernelConfig>,
    pub combine: MoeEpReduceScatterKernelConfig,
    /// `Some` under `ExpertExchange::FixedPattern`, in place of `dispatch` /
    /// `combine`.
    pub fixed_exchange: Option<FixedExpertExchangeConfig>,
    /// `Some` under `ExpertExchange::MegaMoe`, in place of `dispatch`, the
    /// routed experts, `combine` and the shared expert.
    pub mega_moe: Option<MegaMoeKernelConfig>,
    /// `Some` under `kda_tp_gpus > 1`.
    pub kda_gather_scatter: Option<GroupGatherScatterConfig>,
    /// `Some` under `moe_combine_add_in_mhc_post`: the boundary after an MoE
    /// layer (and the last layer's post) with the shared + routed add in the
    /// post kernel.
    pub mhc_post_addend: Option<MhcFusedSumKernelConfig>,
    /// `Some` under `dsa_context_parallel`.
    pub dsa_cp: Option<DsaCpExchangeConfig>,
}

/// The MoE dispatch all-gather for the checkpoint's routed experts.
#[derive(Clone, Debug)]
pub enum Glm53FlashDispatchConfig {
    /// FP8 activations, fp32 router logits and block scales.
    Fp8(MoeEpAllGatherKernelConfig),
    /// Packed NVFP4 activations, E4M3 group scales, top-k weights and IDs.
    Nvfp4(MoeEpQuantizedAllGatherKernelConfig),
}

pub fn build_configs(
    model: &Glm53FlashModelCfg,
    parallel: &Glm53FlashDpAttnEpParallel,
    demand: &ExpertDemand,
) -> std::result::Result<Glm53FlashDpAttnEpConfigs, BuildError> {
    let dp = parallel.dp_size;
    if dp == 0 || model.n_routed_experts % u32::from(dp) != 0 {
        return Err(fit_failed(format!(
            "DP {dp} must be positive and divide {} routed experts",
            model.n_routed_experts
        )));
    }
    // One rank exchanges nothing: the mega MoE runs every expert on its GPU in
    // one launch (DeepGEMM's single-process mode), the other exchanges are
    // collectives a one-GPU group does not run.
    if dp == 1
        && (parallel.expert_exchange != ExpertExchange::MegaMoe || parallel.dsa_context_parallel)
    {
        return Err(fit_failed(format!(
            "DP 1 builds only the mega MoE exchange without context parallelism, got {:?}{}",
            parallel.expert_exchange,
            if parallel.dsa_context_parallel { " with dsa_context_parallel" } else { "" }
        )));
    }
    if parallel.layer_context_parallel && !parallel.dsa_context_parallel {
        return Err(fit_failed(
            "layer_context_parallel extends the DSA context-parallel shape: it needs \
             dsa_context_parallel",
        ));
    }
    let kda_tp = parallel.kda_tp_gpus;
    if kda_tp == 0 || dp % kda_tp != 0 {
        return Err(fit_failed(format!(
            "KDA tensor-parallel group {kda_tp} must divide the {dp} DP ranks"
        )));
    }
    let tp_parallel = |tp_size| Glm53FlashVllmParallel {
        tp_size,
        // Whole routed intermediate; the EP split over DP ranks follows.
        enable_expert_parallel: true,
        max_model_len: parallel.max_model_len,
        gpu_name: parallel.gpu_name.clone(),
        cudagraph_capture_sizes: parallel.cudagraph_capture_sizes.clone(),
        kernel_path: parallel.kernel_path.clone(),
    };
    let mut local = tp_arch::build_configs(model, &tp_parallel(1), demand)?;
    local.kda.merge_gate_b = parallel.kda_gate_b_merged;
    let kda_tp1 = local.kda.clone();
    let gpu = parallel.gpu_name.clone();
    let kda_gather_scatter = if kda_tp > 1 {
        let group = tp_arch::build_configs(model, &tp_parallel(kda_tp), demand)?;
        local.kda = group.kda;
        local.kda.merge_gate_b = parallel.kda_gate_b_merged;
        let gpus = u32::from(kda_tp);
        Some(GroupGatherScatterConfig::new(
            &gpu,
            gpus,
            model.hidden,
            parallel.rank_token_budget * gpus,
        ))
    } else {
        None
    };
    let mega = parallel.expert_exchange == ExpertExchange::MegaMoe;
    if mega && model.quant != Glm53FlashQuant::Nvfp4 {
        return Err(fit_failed(
            "the mega MoE exchange runs DeepGEMM's nvfp4_mega_moe: it needs the NVFP4 checkpoint",
        ));
    }
    // The mega MoE returns routed + shared as one block output: no add to fold.
    let mhc_post_addend = (parallel.moe_combine_add_in_mhc_post && !mega).then(|| {
        // The boundary after a dense layer has no MoE output to add.
        local.groups = split_groups_after_dense(model, std::mem::take(&mut local.groups));
        MhcFusedSumKernelConfig {
            backends: MHC_POST_ADDEND_BACKENDS.to_vec(),
            gpu_name: local.mhc_fused.gpu_name.clone(),
            hidden_size: local.mhc_fused.hidden_size.clone(),
            hc_mult: local.mhc_fused.hc_mult,
            hidden_dtype: local.mhc_fused.hidden_dtype,
            num_partials: 1,
            shared_addend: true,
        }
    });
    let max_total_tokens = parallel.rank_token_budget * u32::from(dp);
    let fixed_exchange = match parallel.expert_exchange {
        ExpertExchange::MeasuredAllgather | ExpertExchange::MegaMoe => None,
        ExpertExchange::FixedPattern if model.quant != Glm53FlashQuant::Nvfp4 => {
            return Err(fit_failed(
                "the fixed-pattern expert exchange moves NVFP4 activations: it needs the \
                 NVFP4 checkpoint",
            ));
        }
        ExpertExchange::FixedPattern => Some(FixedExpertExchangeConfig::new(
            &gpu,
            dp.into(),
            model.hidden,
            model.num_experts_per_tok,
            max_total_tokens,
        )),
    };
    let mega_moe = mega.then(|| MegaMoeKernelConfig {
        backends: MEGA_MOE_BACKENDS.to_vec(),
        gpu_name: gpu.clone(),
        ep_size: dp.into(),
        profiled_ep_size: profiled_ep_size(dp.into()),
        hidden_size: model.hidden.into(),
        intermediate_size: model.moe_intermediate_size.into(),
        num_experts: model.n_routed_experts,
        num_shared_experts: model.n_shared_experts,
        top_k: model.num_experts_per_tok,
        // vLLM MEGA_MOE_NVFP4: per-token NVFP4 dispatch, NVFP4 routed
        // weights, the checkpoint's bf16 shared expert fused.
        activation_dtype: DType::Nvfp4E2m1,
        weight_dtype: DType::Nvfp4E2m1,
        shared_dtype: DType::Bf16,
        max_tokens_per_rank: parallel.rank_token_budget,
        // Every routed layer's demand folded at the group total, as the
        // routed experts of every other exchange are; no redundant slots.
        expert_demand: demand.clone(),
        placement: SlotPlacement::Contiguous,
        // Already the fold: the skewed cells draw from it too.
        skew_demand: None,
    });
    let mut template = local.routed[0].clone();
    template.ep_size = dp;
    if model.quant == Glm53FlashQuant::Nvfp4 {
        template.fused_moe_backends = NVFP4_ROUTED_MOE_BACKENDS.to_vec();
    }
    let routed = Glm53RoutedMoeLocalWorkletConfig::split_for_ep(template, demand.clone());
    let (dispatch, router_select) = match model.quant {
        Glm53FlashQuant::Fp8Block => (
            Glm53FlashDispatchConfig::Fp8(MoeEpAllGatherKernelConfig {
                backends: COLLECTIVE_BACKENDS.to_vec(),
                gpu_name: gpu.clone(),
                num_gpus: dp.into(),
                hidden_size: model.hidden.into(),
                num_experts: model.n_routed_experts.into(),
                hidden_dtype: DType::Fp8E4m3,
                router_dtype: DType::Fp32,
                fabric: "nvlink".into(),
                max_total_tokens,
            }),
            None,
        ),
        Glm53FlashQuant::Nvfp4 => {
            let fp32 = DType::Fp32.size_bytes();
            (
                Glm53FlashDispatchConfig::Nvfp4(MoeEpQuantizedAllGatherKernelConfig {
                    backends: COLLECTIVE_BACKENDS.to_vec(),
                    gpu_name: gpu.clone(),
                    num_gpus: dp.into(),
                    hidden_size: model.hidden.into(),
                    top_k: model.num_experts_per_tok.into(),
                    activation_dtype: DType::Nvfp4E2m1,
                    fabric: "nvlink".into(),
                    max_total_tokens,
                    extra_total_tokens: Vec::new(),
                }),
                Some(ElementwiseKernelConfig {
                    backends: ROUTER_SELECT_BACKENDS.to_vec(),
                    gpu_name: gpu.clone(),
                    input_bytes_per_token: (2 * model.n_routed_experts * fp32).into(),
                    output_bytes_per_token: (model.num_experts_per_tok * (fp32 + 4)).into(),
                }),
            )
        }
    };
    let dsa_cp = parallel.dsa_context_parallel.then(|| {
        DsaCpExchangeConfig::new(
            &parallel.gpu_name,
            dp.into(),
            model.hidden,
            parallel.rank_token_budget,
        )
    });
    Ok(Glm53FlashDpAttnEpConfigs {
        dsa_cp,
        dispatch,
        router_select,
        combine: MoeEpReduceScatterKernelConfig {
            backends: COLLECTIVE_BACKENDS.to_vec(),
            gpu_name: gpu,
            num_gpus: dp.into(),
            hidden_size: model.hidden.into(),
            dtype: ACTIVATION_DTYPE,
            fabric: "nvlink".into(),
            max_total_tokens,
            extra_total_tokens: Vec::new(),
        },
        routed,
        local,
        kda_tp1,
        parallel: parallel.clone(),
        fixed_exchange,
        mega_moe,
        kda_gather_scatter,
        mhc_post_addend,
    })
}

/// Splits each MoE group's layers that follow a dense layer into their own
/// group (`<label>_after_dense`): their attention boundary has no MoE output
/// to sum.
fn split_groups_after_dense(
    model: &Glm53FlashModelCfg,
    groups: Vec<Glm53FlashLayerGroup>,
) -> Vec<Glm53FlashLayerGroup> {
    let mut out = Vec::with_capacity(groups.len() + 1);
    for group in groups {
        let (after_dense, after_moe): (Vec<u32>, Vec<u32>) = group
            .layers
            .iter()
            .partition(|&&layer| layer == 0 || model.is_dense(layer - 1));
        if group.ffn != FfnKind::Moe || after_dense.is_empty() || after_moe.is_empty() {
            out.push(group);
            continue;
        }
        out.push(Glm53FlashLayerGroup {
            label: format!("{}_after_dense", group.label),
            layers: after_dense,
            ..group.clone()
        });
        out.push(Glm53FlashLayerGroup {
            layers: after_moe,
            ..group
        });
    }
    out
}

/// Whether the layer before every layer of `group` is an MoE layer.
fn follows_moe(model: &Glm53FlashModelCfg, group: &Glm53FlashLayerGroup) -> bool {
    group
        .layers
        .iter()
        .all(|&layer| layer > 0 && !model.is_dense(layer - 1))
}

#[derive(Clone, Debug)]
pub struct Glm53FlashDpAttnEpResolved {
    pub raw_cfg: Glm53FlashDpAttnEpConfigs,
    pub local: tp_arch::Glm53FlashVllmResolved,
    pub routed: Vec<Glm53RoutedMoeLocalWorkletResolved>,
}

pub fn resolve_configs(cfgs: &Glm53FlashDpAttnEpConfigs) -> Glm53FlashDpAttnEpResolved {
    Glm53FlashDpAttnEpResolved {
        local: tp_arch::resolve_configs(&cfgs.local),
        routed: cfgs
            .routed
            .iter()
            .map(Glm53RoutedMoeLocalWorklet::resolve_config)
            .collect(),
        raw_cfg: cfgs.clone(),
    }
}

enum Attention {
    Kda(Glm53KdaAttnLocalWorklet),
    Dsa(Glm53DsaAttnLocalWorklet),
}

struct MoeBlock {
    name: String,
    router: Glm53MoeRouterLocalWorklet,
    /// `None` under the mega MoE, which runs it inside the kernel.
    shared_expert: Option<Glm53MlpLocalWorklet>,
    router_select: Option<Op<ElementwiseKernel>>,
    dispatch_quant: Glm53ActivationQuant,
    exchange: Exchange,
    /// Ahead of each EP rank's fused MoE, over the gathered rows. `None` under
    /// `moe_input_copy: false`.
    scale_transpose: Option<Op<ElementwiseKernel>>,
    /// One per EP rank, ranked by routed workload.
    fused_moe: Vec<Op<Nvfp4FusedMoeKernel>>,
    /// `Glm53FlashDpAttnEpParallel::moe_shared_overlap`.
    shared_overlap: f32,
    /// The shared + routed add; `None` when the next mHC post does it.
    combine_glue: Option<Op<ElementwiseKernel>>,
}

enum Exchange {
    Measured {
        dispatch: Dispatch,
        combine: Op<MoeEpReduceScatterKernel>,
    },
    Fixed(FixedExpertExchange),
    /// One launch per rank: dispatch, routed and shared experts, combine.
    Mega(Op<MegaMoeKernel>),
}

enum Ffn {
    Dense(Glm53MlpLocalWorklet),
    Moe(MoeBlock),
}

enum Dispatch {
    Fp8(Op<MoeEpAllGatherKernel>),
    Nvfp4(Op<MoeEpQuantizedAllGatherKernel>),
}

impl Dispatch {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        match self {
            Self::Fp8(op) => op.compile(builder),
            Self::Nvfp4(op) => op.compile(builder),
        }
    }

    fn eval(&self, input: MoeEpCollectiveKernelInput, ev: &mut Evaluator) {
        match self {
            Self::Fp8(op) => push(op, input, ev),
            Self::Nvfp4(op) => push(op, input, ev),
        }
    }
}

/// The mHC boundary ahead of a layer's attention.
enum AttnBoundary {
    /// Layer 0's pre, or a fused post/pre of a single block output.
    Mhc(Boundary),
    /// After an MoE layer under `moe_combine_add_in_mhc_post`: the shared +
    /// routed add read by the post, then the fused post/pre.
    SumAfterMoe(Op<MhcFusedSumPostPreRmsNormKernel>),
}

impl AttnBoundary {
    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        match self {
            Self::Mhc(boundary) => boundary.compile(builder),
            Self::SumAfterMoe(op) => op.compile(builder),
        }
    }
}

/// A fused mHC post/pre boundary, less `saving_us` when the what-if is on.
fn push_mhc_fused(
    op: &Op<MhcFusedPostPreRmsNormKernel>,
    num_tokens: u32,
    saving_us: Option<f64>,
    ev: &mut Evaluator,
) {
    let input = MhcRmsNormKernelInput { num_tokens };
    let Some(saving) = saving_us else {
        return push(op, input, ev);
    };
    let mut metrics = op.kernel.eval(&input);
    let measured = f64::from(metrics.m.time_ms);
    metrics.m.time_ms = (measured - saving / 1e3).max(0.0) as f32;
    metrics.coverage = metrics.coverage | CoverageFlags::EXTRAPOLATED;
    ev.push(metrics, || input.clone().into());
}

struct LayerGroup {
    label: String,
    layers: Vec<u32>,
    attn_boundary: AttnBoundary,
    attn: Attention,
    /// The KDA group's input all-gather and output reduce-scatter; `Some` on
    /// a KDA layer under `kda_tp_gpus > 1`.
    kda_gather_scatter: Option<GroupGatherScatter>,
    ffn_boundary: Op<MhcFusedPostPreRmsNormKernel>,
    ffn: Ffn,
    mhc_fused_saving_us: Option<f64>,
    /// `Some` on a DSA layer under `dsa_context_parallel`.
    dsa_cp: Option<DsaCpLayerExchange>,
    /// `Some` on a KDA layer under `layer_context_parallel`.
    kda_cp: Option<KdaCpSegments>,
}

/// A KDA layer's whole-layer context-parallel work ([`DsaCpScope::Layer`]):
/// each rank runs the KDA layer over its segments of the step's chunks at
/// every head (no KDA TP inside a segment), its chunked prefill three times
/// (the main pass from a zero state, the pass that builds the segment's
/// state map, and the correction from the state the earlier segments leave,
/// each priced as the main one), then the group exchanges the segments'
/// states and the last segment returns the final state to the owner.
struct KdaCpSegments {
    label: String,
    /// The TP1 KDA layer; its `chunk_prefill` is the main pass.
    worklet: Glm53KdaAttnLocalWorklet,
    map: Op<KdaChunkPrefillKernel>,
    correction: Op<KdaChunkPrefillKernel>,
    exchange: KdaCpLayerExchange,
    /// One rank's slot inputs for a step without segments on it, so that
    /// step zeroes its slots without evaluating a placeholder each time.
    /// Filled on first use: building a model must not evaluate a kernel (a
    /// structure-only build has no caches).
    idle_inputs: std::sync::OnceLock<Vec<SlotInput>>,
}

impl KdaCpSegments {
    fn build(
        p: &str,
        kda_tp1: &Glm53KdaAttnLocalWorkletResolved,
        exchange: &KdaCpExchangeConfig,
        bridge: &PerfApiBridge,
    ) -> std::result::Result<Self, BuildError> {
        let kda = format!("{p}.kda_cp.kda");
        let pass = |suffix: &str| {
            atomic(
                &kda,
                suffix,
                kda_tp1.chunk_prefill.clone(),
                KdaChunkPrefillKernel::build,
                bridge,
            )
        };
        Ok(Self {
            label: p.rsplit('.').next().unwrap_or(p).to_string(),
            map: pass("chunk_prefill_map")?,
            correction: pass("chunk_prefill_correction")?,
            worklet: Glm53KdaAttnLocalWorklet::build(kda, kda_tp1.clone(), bridge)?,
            exchange: KdaCpLayerExchange::build(p, exchange, bridge)?,
            idle_inputs: std::sync::OnceLock::new(),
        })
    }

    /// One rank's slot inputs at a placeholder one-token segment.
    fn idle_inputs(&self) -> &[SlotInput] {
        self.idle_inputs.get_or_init(|| {
            let mut builder = CostTreeBuilder::new();
            let root = self.compile_rank(&mut builder);
            let tree = builder.finish(root);
            let mut slots = vec![LeafMetrics::ZERO; tree.n_slots()];
            let mut inputs = Vec::with_capacity(tree.n_slots());
            self.eval_rank(&[1], &mut Evaluator::with_inputs(&mut slots, &mut inputs));
            inputs
        })
    }

    /// Every rank's segments, then the exchange and the return.
    fn compile(&self, dp: usize, builder: &mut CostTreeBuilder) -> CostNode {
        let ranks = (0..dp).map(|_| self.compile_rank(builder)).collect();
        let mut sections = vec![CostNode::Labeled {
            label: format!(
                "{} KDA context-parallel segments [Max over DP ranks: every head, chunked \
                 prefill main + map + correction]",
                self.label
            ),
            child: Box::new(CostNode::Max {
                overlap: 1.0,
                children: ranks,
            }),
        }];
        sections.extend(self.exchange.compile(builder));
        CostNode::Labeled {
            label: format!(
                "{} KDA context parallel [segments -> state exchange -> final state to the \
                 owner; zero without a whole-layer chunk]",
                self.label
            ),
            child: Box::new(CostNode::Sum(sections)),
        }
    }

    fn compile_rank(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            self.worklet.compile(builder),
            self.map.compile(builder),
            self.correction.compile(builder),
        ])
    }

    fn eval(&self, batch: &NormalizedBatch, ev: &mut Evaluator) {
        for rank in &batch.ranks {
            if rank.kda_cp_segments.is_empty() {
                for input in self.idle_inputs() {
                    ev.push(LeafMetrics::ZERO, || input.clone());
                }
            } else {
                self.eval_rank(&rank.kda_cp_segments, ev);
            }
        }
        self.exchange.eval(&batch.kda_cp, ev);
    }

    /// One rank's segments of `tokens` each: the layer over them as
    /// prefill sequences, and the map and correction passes at the main
    /// pass's shape.
    fn eval_rank(&self, tokens: &[u32], ev: &mut Evaluator) {
        self.worklet.eval(
            &Glm53KdaAttnLocalWorkletInput {
                prefill_sequence_lengths: tokens.to_vec(),
                decode_batch_size: 0,
            },
            ev,
        );
        let pass = KdaChunkPrefillKernelInput {
            num_tokens: tokens.iter().sum(),
            max_sequence_length: tokens.iter().copied().max().unwrap_or(0),
            num_decode_sequences: 0,
        };
        push(&self.map, pass.clone(), ev);
        push(&self.correction, pass, ev);
    }
}

impl LayerGroup {
    /// Per rank: attention and the FFN boundary, then the dense FFN or the
    /// main-stream shared expert. Then, for an MoE layer, the expert sections
    /// ([`MoeBlock::compile_expert_sections`]).
    fn compile(&self, dp: usize, kda_groups: usize, builder: &mut CostTreeBuilder) -> CostNode {
        if let (Attention::Kda(worklet), Some(pair)) = (&self.attn, &self.kda_gather_scatter) {
            return self.compile_kda_tp(worklet, pair, dp, kda_groups, builder);
        }
        let ranks = self
            .compile_rank_local(dp, builder)
            .into_iter()
            .map(|(boundary, attn, ffn)| {
                let mut leaves = vec![boundary, attn];
                leaves.extend(ffn);
                CostNode::Sum(leaves)
            })
            .collect();
        let mut body = vec![CostNode::Labeled {
            label: format!(
                "{} [Max over DP ranks: rank-local attention and FFN (an MoE layer's main-stream shared expert)]",
                self.label
            ),
            child: Box::new(CostNode::Max {
                overlap: 1.0,
                children: ranks,
            }),
        }];
        if let Some(exchange) = &self.dsa_cp {
            body.push(self.compile_dsa_cp(exchange, dp, builder));
        }
        if let Some(segments) = &self.kda_cp {
            body.push(segments.compile(dp, builder));
        }
        if let Ffn::Moe(block) = &self.ffn {
            body.extend(block.compile_expert_sections(dp, builder));
        }
        self.scaled(body)
    }

    /// Every rank's attention boundary, attention and FFN-local leaves, minted
    /// rank by rank.
    fn compile_rank_local(
        &self,
        dp: usize,
        builder: &mut CostTreeBuilder,
    ) -> Vec<(CostNode, CostNode, Vec<CostNode>)> {
        (0..dp)
            .map(|_| {
                let boundary = self.attn_boundary.compile(builder);
                let attn = match &self.attn {
                    Attention::Kda(worklet) => worklet.compile(builder),
                    Attention::Dsa(worklet) => worklet.compile(builder),
                };
                (boundary, attn, self.compile_ffn_local(builder))
            })
            .collect()
    }

    /// The context-parallel shape of a DSA layer, beside the rank-local one:
    /// the same rank leaves (minted in the same order, so eval copies them),
    /// split at the scatter before DSA and the KV all-gathers and output
    /// gather after it. Exactly one shape is non-zero per step.
    fn compile_dsa_cp(
        &self,
        exchange: &DsaCpLayerExchange,
        dp: usize,
        builder: &mut CostTreeBuilder,
    ) -> CostNode {
        let mut boundaries = Vec::with_capacity(dp);
        let mut attention = Vec::with_capacity(dp);
        let mut ffn = Vec::with_capacity(dp);
        for (boundary, attn, ffn_local) in self.compile_rank_local(dp, builder) {
            boundaries.push(boundary);
            attention.push(attn);
            ffn.push(CostNode::Sum(ffn_local));
        }
        let max = |children| CostNode::Max {
            overlap: 1.0,
            children,
        };
        let mut sections = vec![
            max(boundaries),
            exchange.compile_scatter(builder),
            CostNode::Labeled {
                label: format!(
                    "{} DSA context parallel [Max over DP ranks: own requests and segments]",
                    self.label
                ),
                child: Box::new(max(attention)),
            },
        ];
        sections.extend(exchange.compile_after(builder));
        sections.push(max(ffn));
        CostNode::Labeled {
            label: format!(
                "{} [DSA context parallel: rank boundary -> hidden scatter -> DSA -> KV \
                 all-gathers -> output gather -> rank FFN; zero without a context-parallel \
                 chunk]",
                self.label
            ),
            child: Box::new(CostNode::Sum(sections)),
        }
    }

    /// KDA-only attention TP: every owner rank runs its boundary, each KDA
    /// group runs its ranks' rows with heads split between its gather and
    /// scatter, and every owner rank runs the rest.
    fn compile_kda_tp(
        &self,
        worklet: &Glm53KdaAttnLocalWorklet,
        pair: &GroupGatherScatter,
        dp: usize,
        kda_groups: usize,
        builder: &mut CostTreeBuilder,
    ) -> CostNode {
        let boundary = (0..dp)
            .map(|_| self.attn_boundary.compile(builder))
            .collect();
        let kda = (0..kda_groups)
            .map(|_| CostNode::Sum(vec![worklet.compile(builder), pair.compile(builder)]))
            .collect();
        let segments = self
            .kda_cp
            .as_ref()
            .map(|segments| segments.compile(dp, builder));
        let ranks = (0..dp)
            .map(|_| CostNode::Sum(self.compile_ffn_local(builder)))
            .collect();
        let mut body = vec![
            CostNode::Labeled {
                label: format!("{} attention boundary [Max over owner ranks]", self.label),
                child: Box::new(CostNode::Max {
                    overlap: 1.0,
                    children: boundary,
                }),
            },
            CostNode::Labeled {
                label: format!(
                    "{} KDA tensor-parallel over the group [Max over groups; {}]",
                    self.label,
                    GroupGatherScatter::PRICING
                ),
                child: Box::new(CostNode::Max {
                    overlap: 1.0,
                    children: kda,
                }),
            },
        ];
        body.extend(segments);
        body.push(CostNode::Labeled {
            label: format!(
                "{} [Max over owner ranks: FFN (an MoE layer's main-stream shared expert)]",
                self.label
            ),
            child: Box::new(CostNode::Max {
                overlap: 1.0,
                children: ranks,
            }),
        });
        if let Ffn::Moe(block) = &self.ffn {
            body.extend(block.compile_expert_sections(dp, builder));
        }
        self.scaled(body)
    }

    fn scaled(&self, body: Vec<CostNode>) -> CostNode {
        CostNode::Labeled {
            label: format!("{} layers {:?}", self.label, self.layers),
            child: Box::new(CostNode::Scale {
                n: self.layers.len() as u32,
                child: Box::new(CostNode::Sum(body)),
            }),
        }
    }

    /// One rank's FFN boundary, then its dense FFN or, for an MoE layer, its
    /// main-stream shared expert (T_r > 256).
    fn compile_ffn_local(&self, builder: &mut CostTreeBuilder) -> Vec<CostNode> {
        let mut leaves = vec![self.ffn_boundary.compile(builder)];
        match &self.ffn {
            Ffn::Dense(worklet) => leaves.push(worklet.compile(builder)),
            Ffn::Moe(block) => {
                leaves.extend(block.shared_expert.as_ref().map(|shared| shared.compile(builder)))
            }
        }
        leaves
    }

    fn eval(&self, batch: &NormalizedBatch, ev: &mut Evaluator) {
        if let (Attention::Kda(worklet), Some(pair)) = (&self.attn, &self.kda_gather_scatter) {
            for rank in &batch.ranks {
                self.eval_attn_boundary(rank.rows, ev);
            }
            for group in &batch.kda_groups {
                eval_kda(worklet, &group.kda, group.kda_idle, ev);
                pair.eval(&group.member_rows, ev);
            }
            if let Some(segments) = &self.kda_cp {
                segments.eval(batch, ev);
            }
            for rank in &batch.ranks {
                self.eval_ffn_local(rank.rows, ev);
            }
        } else {
            let rank_local = ev.filled();
            for rank in &batch.ranks {
                self.eval_attn_boundary(rank.rows, ev);
                match &self.attn {
                    Attention::Kda(worklet) => eval_kda(worklet, &rank.kda, rank.kda_idle, ev),
                    Attention::Dsa(worklet) => worklet.eval(&rank.dsa, ev),
                }
                self.eval_ffn_local(rank.rows, ev);
            }
            if let Some(exchange) = &self.dsa_cp {
                let rank_local = rank_local..ev.filled();
                ev.push_copy(rank_local.clone());
                exchange.eval_scatter(&batch.dsa_cp, ev);
                exchange.eval_after(&batch.dsa_cp, ev);
                let context_parallel = rank_local.end..ev.filled();
                ev.zero_range(if batch.dsa_cp.is_empty() {
                    context_parallel
                } else {
                    rank_local
                });
            }
            if let Some(segments) = &self.kda_cp {
                segments.eval(batch, ev);
            }
        }
        if let Ffn::Moe(block) = &self.ffn {
            block.eval_expert_sections(batch, ev);
        }
    }

    fn eval_attn_boundary(&self, rows: u32, ev: &mut Evaluator) {
        match &self.attn_boundary {
            AttnBoundary::Mhc(Boundary::Fused(op)) => {
                push_mhc_fused(op, rows, self.mhc_fused_saving_us, ev)
            }
            AttnBoundary::Mhc(boundary) => boundary.eval(rows, ev),
            AttnBoundary::SumAfterMoe(op) => {
                push(op, MhcRmsNormKernelInput { num_tokens: rows }, ev)
            }
        }
    }

    fn eval_ffn_local(&self, rows: u32, ev: &mut Evaluator) {
        push_mhc_fused(&self.ffn_boundary, rows, self.mhc_fused_saving_us, ev);
        match &self.ffn {
            Ffn::Dense(worklet) => {
                worklet.eval(&Glm53MlpLocalWorkletInput { num_tokens: rows }, ev)
            }
            Ffn::Moe(block) => {
                if let Some(shared) = &block.shared_expert {
                    shared.eval_or_zero(
                        &Glm53MlpLocalWorkletInput { num_tokens: rows },
                        rows <= SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD,
                        ev,
                    )
                }
            }
        }
    }
}

/// A KDA worklet over `input`, or its slots zeroed when `idle`: a rank (or
/// KDA group) whose only work is whole-layer segments, `input` then being a
/// placeholder decode that keeps the slot order.
fn eval_kda(
    worklet: &Glm53KdaAttnLocalWorklet,
    input: &Glm53KdaAttnLocalWorkletInput,
    idle: bool,
    ev: &mut Evaluator,
) {
    let start = ev.filled();
    worklet.eval(input, ev);
    if idle {
        ev.zero_from(start);
    }
}

impl MoeBlock {
    /// The MoE sections after the rank-local ones: the routed chain beside the
    /// aux-stream shared expert (T_r <= 256), the routed chain alone (no rank
    /// on the aux stream), then the per-rank shared + routed add. Exactly one
    /// chain copy is non-zero per step.
    fn compile_expert_sections(&self, dp: usize, builder: &mut CostTreeBuilder) -> Vec<CostNode> {
        if let Exchange::Mega(op) = &self.exchange {
            return vec![
                self.compile_pre_dispatch(dp, builder),
                CostNode::Labeled {
                    label: format!(
                        "{} (MoE) [DeepGEMM nvfp4 mega MoE over EP{dp}: dispatch, routed experts, \
                         fused bf16 shared expert, combine; busiest rank and group total]",
                        self.name
                    ),
                    child: Box::new(op.compile(builder)),
                },
            ];
        }
        let shared_expert = self
            .shared_expert
            .as_ref()
            .expect("every exchange but the mega MoE runs the shared expert outside it");
        let path = match &self.exchange {
            Exchange::Measured { .. } => format!(
                "all_gatherv -> EP{} routed experts -> reduce_scatterv",
                self.fused_moe.len()
            ),
            Exchange::Fixed(_) => format!(
                "{} around EP{} routed experts",
                FixedExpertExchange::LABEL,
                self.fused_moe.len()
            ),
            Exchange::Mega(_) => unreachable!("returned above"),
        };
        let beside_shared = self.compile_routed_chain(dp, builder);
        let concurrent_shared = CostNode::Labeled {
            label: format!("{}.aux_stream_shared_expert [Max over DP ranks]", self.name),
            child: Box::new(CostNode::Max {
                overlap: 1.0,
                children: (0..dp).map(|_| shared_expert.compile(builder)).collect(),
            }),
        };
        let mut sections = vec![
            CostNode::Labeled {
                label: format!(
                    "{} (MoE) [{path}; beside the aux-stream shared expert at T_r<={}, \
                     Parallel overlap {}]",
                    self.name, SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD, self.shared_overlap
                ),
                child: Box::new(CostNode::Parallel {
                    overlap: self.shared_overlap,
                    children: vec![beside_shared, concurrent_shared],
                }),
            },
            CostNode::Labeled {
                label: format!("{} (MoE) [{path}; no rank on the aux stream]", self.name),
                child: Box::new(self.compile_routed_chain(dp, builder)),
            },
        ];
        if let Some(glue) = &self.combine_glue {
            sections.push(CostNode::Labeled {
                label: format!("{}.combine_glue [Max over DP ranks]", self.name),
                child: Box::new(CostNode::Max {
                    overlap: 1.0,
                    children: (0..dp).map(|_| glue.compile(builder)).collect(),
                }),
            });
        }
        sections
    }

    /// Each rank's gate, top-k select and dispatch quant.
    fn compile_pre_dispatch(&self, dp: usize, builder: &mut CostTreeBuilder) -> CostNode {
        let ranks = (0..dp)
            .map(|_| {
                let mut leaves = vec![self.router.compile(builder)];
                leaves.extend(self.router_select.as_ref().map(|op| op.compile(builder)));
                leaves.push(self.dispatch_quant.compile(builder));
                CostNode::Sum(leaves)
            })
            .collect();
        CostNode::Labeled {
            label: format!(
                "{}.pre_dispatch [Max over DP ranks: gate, select, quant]",
                self.name
            ),
            child: Box::new(CostNode::Max {
                overlap: 1.0,
                children: ranks,
            }),
        }
    }

    /// The main-stream chain: [`Self::compile_pre_dispatch`], then the dispatch,
    /// the routed experts (max over EP ranks) and the combine.
    fn compile_routed_chain(&self, dp: usize, builder: &mut CostTreeBuilder) -> CostNode {
        let pre_dispatch = self.compile_pre_dispatch(dp, builder);
        let dispatch = match &self.exchange {
            Exchange::Measured { dispatch, .. } => dispatch.compile(builder),
            Exchange::Fixed(exchange) => exchange.compile_dispatch(builder),
            Exchange::Mega(_) => unreachable!("the mega MoE has no routed chain"),
        };
        let experts = CostNode::Labeled {
            label: format!("{}.ep_ranks (max over EP ranks)", self.name),
            child: Box::new(CostNode::Max {
                overlap: 1.0,
                children: self
                    .fused_moe
                    .iter()
                    .map(|op| match &self.scale_transpose {
                        Some(transpose) => CostNode::Sum(vec![
                            transpose.compile(builder),
                            op.compile(builder),
                        ]),
                        None => op.compile(builder),
                    })
                    .collect(),
            }),
        };
        let combine = match &self.exchange {
            Exchange::Measured { combine, .. } => combine.compile(builder),
            Exchange::Fixed(exchange) => exchange.compile_combine(builder),
            Exchange::Mega(_) => unreachable!("the mega MoE has no routed chain"),
        };
        CostNode::Sum(vec![pre_dispatch, dispatch, experts, combine])
    }

    fn eval_expert_sections(&self, batch: &NormalizedBatch, ev: &mut Evaluator) {
        let tokens: Vec<u32> = batch.ranks.iter().map(|rank| rank.rows).collect();
        if let Exchange::Mega(op) = &self.exchange {
            self.eval_pre_dispatch(&tokens, ev);
            // Every rank enters with its rows (the common graph size under a
            // CUDA graph, an idle rank's dummy batch eager) and routes only its
            // real tokens; each picks its tile from its own entered rows.
            let routed: Vec<u32> = batch.ranks.iter().map(|rank| rank.routed_rows).collect();
            let input = MegaMoeKernelInput::from_rank_rows(&tokens, &routed);
            push(op, input, ev);
            return;
        }
        let shared_expert = self
            .shared_expert
            .as_ref()
            .expect("every exchange but the mega MoE runs the shared expert outside it");
        let aux_stream = tokens
            .iter()
            .any(|&rows| rows > 0 && rows <= SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD);
        let beside_shared = ev.filled();
        self.eval_routed_chain(batch, &tokens, ev);
        let beside_shared = beside_shared..ev.filled();
        for &rows in &tokens {
            shared_expert.eval_or_zero(
                &Glm53MlpLocalWorkletInput { num_tokens: rows },
                rows > SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD,
                ev,
            );
        }
        let alone = ev.filled();
        ev.push_copy(beside_shared.clone());
        ev.zero_range(if aux_stream {
            alone..ev.filled()
        } else {
            beside_shared
        });
        if let Some(glue) = &self.combine_glue {
            for &rows in &tokens {
                push(glue, ElementwiseKernelInput { num_tokens: rows }, ev);
            }
        }
    }

    fn eval_pre_dispatch(&self, tokens: &[u32], ev: &mut Evaluator) {
        for &rows in tokens {
            self.router
                .eval(&Glm53MoeRouterLocalWorkletInput { num_tokens: rows }, ev);
            if let Some(select) = &self.router_select {
                push(select, ElementwiseKernelInput { num_tokens: rows }, ev);
            }
            self.dispatch_quant.eval_or_zero(rows, false, ev);
        }
    }

    fn eval_routed_chain(&self, batch: &NormalizedBatch, tokens: &[u32], ev: &mut Evaluator) {
        self.eval_pre_dispatch(tokens, ev);
        match &self.exchange {
            Exchange::Measured { dispatch, .. } => dispatch.eval(
                MoeEpCollectiveKernelInput {
                    per_rank_tokens: tokens.to_vec(),
                },
                ev,
            ),
            Exchange::Fixed(exchange) => exchange.eval_dispatch(tokens, ev),
            Exchange::Mega(_) => unreachable!("the mega MoE has no routed chain"),
        }
        let input = Nvfp4FusedMoeKernelInput {
            num_tokens: batch.gathered_tokens,
        };
        for op in &self.fused_moe {
            if let Some(transpose) = &self.scale_transpose {
                let num_tokens = batch.gathered_tokens;
                push(transpose, ElementwiseKernelInput { num_tokens }, ev);
            }
            push(op, input.clone(), ev);
        }
        match &self.exchange {
            Exchange::Measured { combine, .. } => push(
                combine,
                MoeEpCollectiveKernelInput {
                    per_rank_tokens: tokens.to_vec(),
                },
                ev,
            ),
            Exchange::Fixed(exchange) => exchange.eval_combine(tokens, ev),
            Exchange::Mega(_) => unreachable!("the mega MoE has no routed chain"),
        }
    }
}

pub struct Glm53FlashDpAttnEpModel {
    /// The weights it keeps, set by the builder that knows the model config.
    pub weights: Option<WeightLayout>,
    pub name: String,
    pub dp_size: u16,
    /// KDA-only attention TP group size; 1 is plain DP attention.
    pub kda_tp_gpus: u16,
    pub max_model_len: u32,
    /// Query rows each decode request presents: 1, or `k + 1` for a
    /// speculative verify.
    pub verify_width: u32,
    cudagraph_capture_sizes: Vec<u32>,
    expert_exchange: ExpertExchange,
    embedding: Op<ElementwiseKernel>,
    hc_expand: Op<ElementwiseKernel>,
    groups: Vec<LayerGroup>,
    terminal_post: MhcTerminalPostOp,
    hc_contract_mean: Op<ElementwiseKernel>,
    final_norm: Op<RmsNormKernel>,
    lm_head: Op<SingleGemmKernel>,
    kv_cache_layout: KvCacheLayout,
    /// The RecoverSSM commit a verify graph's KDA layers need, per owner rank;
    /// `None` at width 1.
    pub(crate) kda_commit: Option<tp_arch::KdaCommitPlan>,
    /// A verify graph whose KDA layers store a state per position and so need
    /// no commit.
    pub(crate) kda_commitless_verify: bool,
    /// `Some` under `dsa_context_parallel`.
    dsa_cp: Option<DsaCpModel>,
    /// Compiled with `layer_context_parallel`: prices whole-layer chunks.
    layer_context_parallel: bool,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
}

/// What the DSA context-parallel shape needs beyond the layers' exchanges.
struct DsaCpModel {
    broadcast: DsaCpPrefixBroadcast,
    /// One DSA layer's worklet on its own tree, to price a rank's DSA work
    /// for the water-fill split.
    probe: Glm53DsaAttnLocalWorklet,
    probe_flat: Vec<FlatCostNode>,
    probe_slots: usize,
    /// The DSA parts of the owner layout: what a peer holds of a request.
    copy_layout: KvCacheLayout,
}

/// The KV parts a DSA context-parallel peer copies.
pub(crate) const DSA_COPY_PARTS: [&str; 3] = ["mla", "indexer", "kpool_tail"];

impl DsaCpModel {
    /// Bytes of the DSA KV of `tokens` context tokens, every DSA layer: the
    /// prefix a broadcast moves (the kpool tail with any prefix).
    fn prefix_bytes(&self, tokens: u32) -> u64 {
        if tokens == 0 {
            return 0;
        }
        self.copy_layout
            .parts
            .iter()
            .map(|part| part.one_copy_bytes_at(u64::from(tokens)))
            .sum()
    }
}

pub fn build(
    name: String,
    resolved: Glm53FlashDpAttnEpResolved,
    bridge: &PerfApiBridge,
) -> std::result::Result<Glm53FlashDpAttnEpModel, BuildError> {
    let cfg = &resolved.raw_cfg;
    let local = &cfg.local;
    let n = name.as_str();
    // Each owner rank holds its requests' whole KV and all 64 KDA heads of
    // their state (a KDA group's ranks hold equal head slices of equal request
    // counts): the cache and the commit are the TP1 ones, at the verify width.
    let mut tp1_cfg = local.clone();
    tp1_cfg.kda = cfg.kda_tp1.clone();
    tp1_cfg.kda.decode_query_len = local.kda.decode_query_len;
    tp1_cfg.kda.ssm_state_dtype = local.kda.ssm_state_dtype;
    tp1_cfg.kda.spec_verify = local.kda.spec_verify;
    let tp1 = tp_arch::resolve_configs(&tp1_cfg);
    // A whole-layer segment runs every head of the TP1 layer and exchanges
    // one request's TP1 state.
    let kda_cp = cfg.parallel.layer_context_parallel.then(|| {
        let kda = &tp1.kda.raw_cfg;
        KdaCpExchangeConfig::new(
            &cfg.parallel.gpu_name,
            cfg.parallel.dp_size.into(),
            kda.num_heads.get(),
            kda.head_dim.get(),
            tp1.kda.ssm_state_bytes_per_request.into(),
        )
    });
    let mut groups = Vec::with_capacity(local.groups.len());
    for group in &local.groups {
        let kda_cp = kda_cp.as_ref().map(|exchange| (&tp1.kda, exchange));
        groups.push(build_group(n, group, &resolved, kda_cp, bridge)?);
    }
    let model_cfg = &local.model;
    let dsa_layers = model_cfg.num_dsa_layers();
    let kda_layers = model_cfg.kda_layers.len() as u32;
    let kda_state_bytes = tp_arch::kda_layer_state_bytes_per_request(&tp1);
    let kv_cache_layout = tp_arch::hybrid_kv_cache_layout(
        model_cfg,
        kda_state_bytes,
        tp_arch::kda_layer_state_precision(&tp1),
        dsa_layers,
        kda_layers,
        kda_layers.div_ceil(dsa_layers.max(1)),
        tp1.kda.state_pages_per_request,
        tp_arch::hybrid_block_tokens(kda_state_bytes, u64::from(model_cfg.kv_lora_rank)),
        1,
    );
    let terminal_post = {
        let post = MhcTerminalPostConfig {
            mhc: local.mhc.clone(),
            pre_backends: local.mhc.backends.clone(),
            fused_backends: local.mhc.backends.clone(),
        };
        let name = format!("{n}.final_mhc_post");
        match &cfg.mhc_post_addend {
            // The last layer is an MoE layer: its add moves into this post.
            Some(sum) if !model_cfg.is_dense(model_cfg.num_layers - 1) => {
                MhcTerminalPostOp::build_after_moe_sum(name, post, sum.clone(), bridge)?
            }
            _ => MhcTerminalPostOp::build(name, post, bridge)?,
        }
    };
    let mut model = Glm53FlashDpAttnEpModel {
        weights: None,
        embedding: atomic(
            n,
            "embedding",
            local.embedding.clone(),
            ElementwiseKernel::build,
            bridge,
        )?,
        hc_expand: atomic(
            n,
            "hc_expand",
            local.hc_expand.clone(),
            ElementwiseKernel::build,
            bridge,
        )?,
        groups,
        terminal_post,
        hc_contract_mean: atomic(
            n,
            "hc_contract_mean",
            local.hc_contract_mean.clone(),
            ElementwiseKernel::build,
            bridge,
        )?,
        final_norm: atomic(
            n,
            "final_norm",
            local.final_norm.clone(),
            RmsNormKernel::build,
            bridge,
        )?,
        lm_head: atomic(
            n,
            "lm_head",
            local.lm_head.clone(),
            SingleGemmKernel::build,
            bridge,
        )?,
        dp_size: cfg.parallel.dp_size,
        kda_tp_gpus: cfg.parallel.kda_tp_gpus,
        max_model_len: cfg.parallel.max_model_len,
        verify_width: tp_arch::verify_width(local)?,
        cudagraph_capture_sizes: {
            let mut sizes = cfg.parallel.cudagraph_capture_sizes.clone();
            sizes.sort_unstable();
            sizes.dedup();
            sizes
        },
        expert_exchange: cfg.parallel.expert_exchange,
        dsa_cp: match &cfg.dsa_cp {
            None => None,
            Some(exchange) => {
                let probe = Glm53DsaAttnLocalWorklet::build(
                    format!("{n}.dsa_cp_split_probe.dsa"),
                    resolved.local.dsa.clone(),
                    bridge,
                )?;
                let mut probe_builder = CostTreeBuilder::new();
                let root = probe.compile(&mut probe_builder);
                let probe_tree = probe_builder.finish(root);
                let mut copy_layout = KvCacheLayout::new().with_engine(kv_cache_layout.engine);
                for part in &kv_cache_layout.parts {
                    if DSA_COPY_PARTS.contains(&part.name) {
                        copy_layout = copy_layout.with_part(part.clone());
                    }
                }
                Some(DsaCpModel {
                    broadcast: DsaCpPrefixBroadcast::build(n, exchange, bridge)?,
                    probe,
                    probe_flat: probe_tree.flatten(),
                    probe_slots: probe_tree.n_slots(),
                    copy_layout,
                })
            }
        },
        layer_context_parallel: cfg.parallel.layer_context_parallel,
        kv_cache_layout,
        kda_commit: tp_arch::kda_commit_plan(&tp1),
        kda_commitless_verify: tp_arch::commitless_verify(&tp1),
        cost_flat: Vec::new(),
        n_slots: 0,
        name,
    };
    let tree = model.cost_tree();
    model.cost_flat = tree.flatten();
    model.n_slots = tree.n_slots();
    Ok(model)
}

fn build_group(
    n: &str,
    group: &Glm53FlashLayerGroup,
    resolved: &Glm53FlashDpAttnEpResolved,
    kda_cp: Option<(&Glm53KdaAttnLocalWorkletResolved, &KdaCpExchangeConfig)>,
    bridge: &PerfApiBridge,
) -> std::result::Result<LayerGroup, BuildError> {
    let cfg = &resolved.raw_cfg;
    let local = &cfg.local;
    let prefix = format!("{n}.{}", group.label);
    let p = prefix.as_str();
    let attn_boundary = match &cfg.mhc_post_addend {
        _ if group.opens_stream => AttnBoundary::Mhc(Boundary::Pre(atomic(
            p,
            "attn_mhc_pre",
            local.mhc.clone(),
            MhcPreRmsNormKernel::build,
            bridge,
        )?)),
        Some(sum) if follows_moe(&local.model, group) => AttnBoundary::SumAfterMoe(atomic(
            p,
            "attn_mhc_sum_post_pre",
            sum.clone(),
            MhcFusedSumPostPreRmsNormKernel::build,
            bridge,
        )?),
        _ => AttnBoundary::Mhc(Boundary::Fused(atomic(
            p,
            "attn_mhc_post_pre",
            local.mhc_fused.clone(),
            MhcFusedPostPreRmsNormKernel::build,
            bridge,
        )?)),
    };
    let attn = match group.attn {
        AttnKind::Kda => Attention::Kda(Glm53KdaAttnLocalWorklet::build(
            format!("{p}.kda"),
            resolved.local.kda.clone(),
            bridge,
        )?),
        AttnKind::Dsa => Attention::Dsa(Glm53DsaAttnLocalWorklet::build(
            format!("{p}.dsa"),
            resolved.local.dsa.clone(),
            bridge,
        )?),
    };
    let kda_gather_scatter = match (&cfg.kda_gather_scatter, group.attn) {
        (Some(pair), AttnKind::Kda) => Some(GroupGatherScatter::build(p, pair.clone(), bridge)?),
        _ => None,
    };
    let ffn = match group.ffn {
        FfnKind::Dense => Ffn::Dense(Glm53MlpLocalWorklet::build(
            format!("{p}.dense_ffn"),
            resolved.local.dense_ffn.clone(),
            bridge,
        )?),
        FfnKind::Moe => Ffn::Moe(build_moe(format!("{p}.moe"), resolved, bridge)?),
    };
    Ok(LayerGroup {
        label: group.label.clone(),
        layers: group.layers.clone(),
        attn_boundary,
        attn,
        kda_gather_scatter,
        ffn_boundary: atomic(
            p,
            "ffn_mhc_post_pre",
            local.mhc_fused.clone(),
            MhcFusedPostPreRmsNormKernel::build,
            bridge,
        )?,
        ffn,
        mhc_fused_saving_us: cfg.parallel.mhc_fused_saving_us,
        dsa_cp: match (&cfg.dsa_cp, group.attn) {
            (Some(exchange), AttnKind::Dsa) => {
                Some(DsaCpLayerExchange::build(p, exchange, bridge)?)
            }
            _ => None,
        },
        kda_cp: match (kda_cp, group.attn) {
            (Some((kda_tp1, exchange)), AttnKind::Kda) => {
                Some(KdaCpSegments::build(p, kda_tp1, exchange, bridge)?)
            }
            _ => None,
        },
    })
}

fn build_moe(
    moe: String,
    resolved: &Glm53FlashDpAttnEpResolved,
    bridge: &PerfApiBridge,
) -> std::result::Result<MoeBlock, BuildError> {
    let cfg = &resolved.raw_cfg;
    let local = &cfg.local;
    let m = moe.as_str();
    // Built in launch order: router, shared expert, select, dispatch quant,
    // dispatch, scale transpose, experts, combine, combine add.
    let router = Glm53MoeRouterLocalWorklet::build(
        format!("{m}.router"),
        Glm53MoeRouterLocalWorklet::resolve_config(&local.router),
        cfg.parallel.router_gate_once,
        bridge,
    )?;
    let scale_transpose = local
        .routed_scale_transpose
        .clone()
        .filter(|_| cfg.parallel.moe_input_copy)
        .map(|transpose| {
            atomic(
                m,
                "routed_scale_transpose",
                transpose,
                ElementwiseKernel::build,
                bridge,
            )
        })
        .transpose()?;
    let mega = cfg
        .mega_moe
        .clone()
        .map(|mega| atomic(m, "mega_moe", mega, MegaMoeKernel::build, bridge))
        .transpose()?;
    let shared_expert = mega
        .is_none()
        .then(|| {
            Glm53MlpLocalWorklet::build(
                format!("{m}.shared_expert"),
                resolved.local.shared_expert.clone(),
                bridge,
            )
        })
        .transpose()?;
    let router_select = cfg
        .router_select
        .clone()
        .map(|select| atomic(m, "router_select", select, ElementwiseKernel::build, bridge))
        .transpose()?;
    let dispatch_quant = Glm53ActivationQuant::build(
        m,
        "dispatch_quant",
        resolved.routed[0].input_quant.clone(),
        bridge,
    )?;
    let fixed = cfg
        .fixed_exchange
        .as_ref()
        .map(|fixed| FixedExpertExchange::build(m, fixed.clone(), bridge))
        .transpose()?;
    let dispatch = match (&fixed, cfg.dispatch.clone()) {
        _ if mega.is_some() => None,
        (Some(_), _) => None,
        (None, Glm53FlashDispatchConfig::Fp8(dispatch)) => Some(Dispatch::Fp8(atomic(
            m,
            "dispatch_all_gather",
            dispatch,
            MoeEpAllGatherKernel::build,
            bridge,
        )?)),
        (None, Glm53FlashDispatchConfig::Nvfp4(dispatch)) => Some(Dispatch::Nvfp4(atomic(
            m,
            "dispatch_all_gather",
            dispatch,
            MoeEpQuantizedAllGatherKernel::build,
            bridge,
        )?)),
    };
    let fused_moe = resolved
        .routed
        .iter()
        .filter(|_| mega.is_none())
        .enumerate()
        .map(|(rank, routed)| {
            atomic(
                m,
                &format!("routed_rank{rank}.fused_moe"),
                routed.fused_moe.clone(),
                Nvfp4FusedMoeKernel::build,
                bridge,
            )
        })
        .collect::<std::result::Result<_, _>>()?;
    let exchange = match (mega, fixed, dispatch) {
        (Some(mega), _, _) => Exchange::Mega(mega),
        (None, Some(fixed), _) => Exchange::Fixed(fixed),
        (None, None, Some(dispatch)) => Exchange::Measured {
            dispatch,
            combine: atomic(
                m,
                "combine_reduce_scatter",
                cfg.combine.clone(),
                MoeEpReduceScatterKernel::build,
                bridge,
            )?,
        },
        (None, None, None) => unreachable!("a measured exchange builds its dispatch"),
    };
    // The mega MoE's output is already routed + shared: no add.
    let combine_glue = (cfg.mhc_post_addend.is_none() && cfg.mega_moe.is_none())
        .then(|| {
            atomic(
                m,
                "combine_glue",
                local.moe_combine_glue.clone(),
                ElementwiseKernel::build,
                bridge,
            )
        })
        .transpose()?;
    Ok(MoeBlock {
        router,
        scale_transpose,
        shared_expert,
        router_select,
        dispatch_quant,
        exchange,
        fused_moe,
        shared_overlap: cfg.parallel.moe_shared_overlap,
        combine_glue,
        name: moe,
    })
}

impl Glm53FlashDpAttnEpModel {
    pub fn cost_tree(&self) -> CostTree {
        let mut builder = CostTreeBuilder::new();
        let root = self.compile_root(&mut builder);
        builder.finish(root)
    }

    /// The whole forward as one node in `builder`, so a speculative model can
    /// compile it beside its draft stage. [`Self::eval_into`] fills it.
    pub(crate) fn compile_root(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let dp = usize::from(self.dp_size);
        let prologue = (0..dp)
            .map(|_| {
                CostNode::Sum(vec![
                    self.embedding.compile(builder),
                    self.hc_expand.compile(builder),
                ])
            })
            .collect();
        let mut children = vec![CostNode::Labeled {
            label: format!("{}.prologue [Max over DP ranks]", self.name),
            child: Box::new(CostNode::Max {
                overlap: 1.0,
                children: prologue,
            }),
        }];
        if let Some(dsa_cp) = &self.dsa_cp {
            children.push(CostNode::Labeled {
                label: format!(
                    "{}.dsa_cp_prefix_broadcast [each owner's prefix DSA KV to its peers, every \
                     DSA layer in one buffer; zero without a context-parallel chunk]",
                    self.name
                ),
                child: Box::new(dsa_cp.broadcast.compile(builder)),
            });
        }
        let kda_groups = usize::from(self.dp_size / self.kda_tp_gpus);
        for group in &self.groups {
            children.push(group.compile(dp, kda_groups, builder));
        }
        let epilogue = (0..dp)
            .map(|_| {
                CostNode::Sum(vec![
                    self.terminal_post.compile(builder),
                    self.hc_contract_mean.compile(builder),
                    self.final_norm.compile(builder),
                    self.lm_head.compile(builder),
                ])
            })
            .collect();
        children.push(CostNode::Labeled {
            label: format!("{}.epilogue [Max over DP ranks]", self.name),
            child: Box::new(CostNode::Max {
                overlap: 1.0,
                children: epilogue,
            }),
        });
        CostNode::Labeled {
            label: format!(
                "{} (Glm53FlashDpAttnEpModel) [attention DP{}/TP1{}; MoE EP{} {}; \
                 timing_context<={}]",
                self.name,
                self.dp_size,
                if self.kda_tp_gpus > 1 {
                    format!(
                        " (KDA layers TP{} over groups of owner ranks)",
                        self.kda_tp_gpus
                    )
                } else {
                    String::new()
                },
                self.dp_size,
                match self.expert_exchange {
                    ExpertExchange::FixedPattern => "fixed-pattern all-gather + reduce-scatter",
                    ExpertExchange::MeasuredAllgather => "all_gatherv/reduce_scatterv",
                    ExpertExchange::MegaMoe => "DeepGEMM nvfp4 mega MoE",
                },
                self.max_model_len
            ),
            child: Box::new(CostNode::Sum(children)),
        }
    }

    /// Fill [`Self::compile_root`]'s slots; `dsa_cp` are the step's DSA
    /// context-parallel chunks (empty unless compiled with
    /// `dsa_context_parallel`).
    pub(crate) fn eval_into(
        &self,
        input: &UnifiedArchInput,
        dsa_cp: &[DsaCpChunk],
        ev: &mut Evaluator,
    ) {
        let mut batch = self
            .normalize(input, dsa_cp)
            .unwrap_or_else(|reason| panic!("invalid Glm53FlashDpAttnEpModel input: {reason}"));
        for rank in &batch.ranks {
            let tokens = ElementwiseKernelInput {
                num_tokens: rank.rows,
            };
            push(&self.embedding, tokens.clone(), ev);
            push(&self.hc_expand, tokens, ev);
        }
        if let Some(model) = &self.dsa_cp {
            let mut owners = vec![0_u64; usize::from(self.dp_size)];
            for chunk in dsa_cp {
                owners[usize::from(chunk.owner)] +=
                    model.prefix_bytes(chunk.broadcast_prefix_tokens);
            }
            batch.dsa_cp.broadcast_bytes = owners;
            model.broadcast.eval(&batch.dsa_cp, ev);
        }
        for group in &self.groups {
            group.eval(&batch, ev);
        }
        for rank in &batch.ranks {
            self.terminal_post.eval(
                &MhcTerminalPostInput {
                    num_tokens: rank.rows,
                },
                ev,
            );
            push(
                &self.hc_contract_mean,
                ElementwiseKernelInput {
                    num_tokens: rank.rows,
                },
                ev,
            );
            push(&self.final_norm, RmsNormKernelInput { m: rank.rows }, ev);
            let rows = SingleGemmKernelInput {
                m: rank.logits_rows,
            };
            if rank.logits_rows == 0 {
                ev.push(LeafMetrics::ZERO, || rows.into());
            } else {
                push(&self.lm_head, rows, ev);
            }
        }
    }

    fn eval_checked(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        slots.clear();
        slots.resize(self.n_slots, LeafMetrics::ZERO);
        let mut evaluator = match inputs {
            Some(inputs) => Evaluator::with_inputs(slots, inputs),
            None => Evaluator::new(slots),
        };
        self.eval_into(batch, &[], &mut evaluator);
        assert_eq!(
            evaluator.filled(),
            self.n_slots,
            "eval must fill every compiled slot"
        );
        drop(evaluator);
        CostTree::aggregate(&self.cost_flat, slots, scratch)
    }

    fn normalize(
        &self,
        input: &UnifiedArchInput,
        dsa_cp: &[DsaCpChunk],
    ) -> std::result::Result<NormalizedBatch, String> {
        if !dsa_cp.is_empty() && self.dsa_cp.is_none() {
            return Err("DSA context-parallel chunks need dsa_context_parallel".into());
        }
        if !self.layer_context_parallel
            && dsa_cp.iter().any(|chunk| chunk.scope == DsaCpScope::Layer)
        {
            return Err("whole-layer context-parallel chunks need layer_context_parallel".into());
        }
        normalize_input(
            input,
            dsa_cp,
            self.dp_size,
            self.kda_tp_gpus,
            self.max_model_len,
            self.verify_width,
            &self.cudagraph_capture_sizes,
        )
    }

    /// Validate `input` with its DSA context-parallel chunks.
    pub(crate) fn check_input_with(
        &self,
        input: &UnifiedArchInput,
        dsa_cp: &[DsaCpChunk],
    ) -> std::result::Result<(), String> {
        self.normalize(input, dsa_cp).map(|_| ())
    }

    /// The DSA context-parallel facts, `None` unless compiled for it.
    pub(crate) fn dsa_context_parallel(&self) -> Option<DsaCpFacts> {
        self.dsa_cp.as_ref().map(|model| DsaCpFacts {
            copy_layout: model.copy_layout.clone(),
            ranks: self.dp_size,
            layer_scope: self.layer_context_parallel,
        })
    }

    /// One DSA layer's time on a rank running its own `prefill_chunk_pairs`,
    /// the context-parallel `segments` and decodes at `decode_kv_lens` (each
    /// the verify width of rows): what the water-fill split levels. Zero for
    /// no work.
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
        let dsa = dsa_with_segments(
            prefill_chunk_pairs,
            segments,
            decode_kv_lens,
            self.verify_width,
        );
        let mut slots = vec![LeafMetrics::ZERO; model.probe_slots];
        let mut scratch = Vec::new();
        let mut evaluator = Evaluator::new(&mut slots);
        model.probe.eval(&dsa, &mut evaluator);
        drop(evaluator);
        f64::from(
            CostTree::aggregate(&model.probe_flat, &slots, &mut scratch)
                .m
                .time_ms,
        )
    }
}

impl IterwiseUnifiedModel for Glm53FlashDpAttnEpModel {
    fn weight_layout(&self) -> Option<WeightLayout> {
        self.weights.clone()
    }

    fn check_input(&self, batch: &UnifiedArchInput) -> Result<(), String> {
        self.normalize(batch, &[]).map(|_| ())
    }

    /// One DP rank's cache for a request (the rank that owns it): the DSA
    /// layers' KV and all 64 KDA heads of 34 layers.
    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    /// The kpool DSA's top-k cap makes necessary work per-request in context.
    fn logs_decode_kv_lens(&self) -> bool {
        true
    }

    fn gpus_per_replica(&self) -> u16 {
        self.dp_size
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.dp_size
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
        self.eval_checked(batch, slots, scratch, None)
    }

    fn eval_iter_with_inputs(
        &self,
        batch: &UnifiedArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: &mut Vec<SlotInput>,
    ) -> LeafMetrics {
        let total = self.eval_checked(batch, slots, scratch, Some(inputs));
        assert_eq!(
            inputs.len(),
            self.n_slots,
            "slot inputs must align with compiled slots"
        );
        total
    }
}

/// One DP rank's view of an iteration.
struct RankBatch {
    /// Rows every kernel outside attention runs on: the scheduled tokens (a
    /// whole-layer chunk's on its segments' ranks, not its owner's), the
    /// dummy batch of an idle rank, or the common graph size.
    rows: u32,
    /// The rank's scheduled tokens, the rows it routes to the experts: vLLM
    /// marks CUDA-graph padding and an idle rank's whole dummy batch
    /// `is_padding` (`gpu_model_runner.py` `_prepare_padding_mask`, the dummy
    /// run passes 0 unpadded tokens) and MegaMoE routes those rows nowhere
    /// (`VLLM_MOE_SKIP_PADDING`, on by default).
    routed_rows: u32,
    /// lm_head rows: one per prefill request plus every verify row of a
    /// decode request (none for a dummy batch). A whole-layer chunk's row
    /// stays with its owner.
    logits_rows: u32,
    /// The rank's own KDA work (whole-layer chunks are not in it).
    kda: Glm53KdaAttnLocalWorkletInput,
    /// The rank has no own KDA work, only whole-layer segments: `kda` is a
    /// placeholder whose slots are zeroed.
    kda_idle: bool,
    /// `rows` less the whole-layer segments' tokens: what a KDA group
    /// gathers from the rank.
    kda_rows: u32,
    /// Tokens of each whole-layer segment the rank runs.
    kda_cp_segments: Vec<u32>,
    dsa: Glm53DsaAttnLocalWorkletInput,
}

/// One KDA tensor-parallel group under `kda_tp_gpus > 1`.
struct KdaGroupBatch {
    /// Each member rank's own rows.
    member_rows: Vec<u32>,
    /// The members' requests together.
    kda: Glm53KdaAttnLocalWorkletInput,
    /// No member has own KDA work (`RankBatch::kda_idle`).
    kda_idle: bool,
}

struct NormalizedBatch {
    ranks: Vec<RankBatch>,
    /// Empty unless `kda_tp_gpus > 1`.
    kda_groups: Vec<KdaGroupBatch>,
    /// Rows every EP rank's fused MoE reads after the all-gather.
    gathered_tokens: u32,
    /// The DSA context-parallel chunks' traffic (empty without any).
    dsa_cp: DsaCpTraffic,
    /// The whole-layer chunks' KDA traffic.
    kda_cp: KdaCpTraffic,
}

/// A placeholder KDA input: one decode request.
fn placeholder_kda() -> Glm53KdaAttnLocalWorkletInput {
    Glm53KdaAttnLocalWorkletInput {
        prefill_sequence_lengths: Vec::new(),
        decode_batch_size: 1,
    }
}

fn normalize_input(
    input: &UnifiedArchInput,
    dsa_cp: &[DsaCpChunk],
    dp_size: u16,
    kda_tp_gpus: u16,
    max_model_len: u32,
    verify_width: u32,
    sorted_capture_sizes: &[u32],
) -> std::result::Result<NormalizedBatch, String> {
    let dp = usize::from(dp_size);
    if input.groups.len() != dp {
        return Err(format!(
            "expected {dp} attention-DP groups, got {}",
            input.groups.len()
        ));
    }
    // A one-partition worker sends no per-source-rank counts (contract
    // `UnifiedArchInput`): at DP 1 the one group is the one source rank.
    let one_rank = [input.groups[0].batch_tokens];
    let source_tokens: &[u32] = if dp == 1 && input.tokens_per_source_rank.is_empty() {
        &one_rank
    } else {
        &input.tokens_per_source_rank
    };
    if source_tokens.len() != dp {
        return Err(format!(
            "expected {dp} EP source-rank token counts, got {}",
            source_tokens.len()
        ));
    }
    let mut ranks = Vec::with_capacity(dp);
    for (rank, group) in input.groups.iter().enumerate() {
        let mut prefill_tokens = 0_u32;
        for (request, &(prefix, append)) in group.prefill_chunk_pairs.iter().enumerate() {
            if append == 0 {
                return Err(format!(
                    "rank {rank} prefill request {request} append must be nonzero"
                ));
            }
            let context = prefix
                .checked_add(append)
                .ok_or_else(|| format!("rank {rank} prefill request {request} overflows u32"))?;
            if context > max_model_len {
                return Err(format!(
                    "rank {rank} prefill request {request} context {context} exceeds \
                     max_model_len {max_model_len}"
                ));
            }
            prefill_tokens = prefill_tokens
                .checked_add(append)
                .ok_or("prefill token sum overflows u32")?;
        }
        if group.prefill_tokens != prefill_tokens {
            return Err(format!(
                "rank {rank} prefill_tokens {} must equal append sum {prefill_tokens}",
                group.prefill_tokens
            ));
        }
        for (request, &context) in group.decode_kv_lens.iter().enumerate() {
            if !(verify_width..=max_model_len).contains(&context) {
                return Err(format!(
                    "rank {rank} decode request {request} context {context} must be in \
                     {verify_width}..={max_model_len}"
                ));
            }
        }
        let decode_tokens = group.decode_kv_lens.len() as u32 * verify_width;
        if group.decode_tokens != decode_tokens {
            return Err(format!(
                "rank {rank} decode_tokens {} must equal decode_kv_lens length x verify \
                 width {verify_width}",
                group.decode_tokens
            ));
        }
        let total = prefill_tokens + decode_tokens;
        if group.batch_tokens != total || source_tokens[rank] != total {
            return Err(format!(
                "rank {rank} batch_tokens {} and source-rank tokens {} must equal \
                 prefill+decode {total}",
                group.batch_tokens, source_tokens[rank]
            ));
        }
        // Whole-layer chunks leave their owner's rows and KDA; their
        // segments join their ranks'.
        let moved: Vec<usize> = dsa_cp
            .iter()
            .filter(|chunk| chunk.scope == DsaCpScope::Layer && usize::from(chunk.owner) == rank)
            .map(|chunk| chunk.pair_index as usize)
            .collect();
        let kda_cp_segments: Vec<u32> = dsa_cp
            .iter()
            .filter(|chunk| chunk.scope == DsaCpScope::Layer)
            .flat_map(|chunk| &chunk.segments)
            .filter(|segment| usize::from(segment.rank) == rank)
            .map(|segment| segment.tokens)
            .collect();
        let own_pairs: Vec<(u32, u32)> = group
            .prefill_chunk_pairs
            .iter()
            .enumerate()
            .filter(|(index, _)| !moved.contains(index))
            .map(|(_, &pair)| pair)
            .collect();
        let own_total = total
            - group
                .prefill_chunk_pairs
                .iter()
                .enumerate()
                .filter(|(index, _)| moved.contains(index))
                .map(|(_, &(_, append))| append)
                .sum::<u32>();
        let segment_tokens: u32 = kda_cp_segments.iter().sum();
        let scheduled = own_total
            .checked_add(segment_tokens)
            .ok_or("rank rows overflow u32")?;
        let kda_idle = own_total == 0 && segment_tokens > 0;
        let (kda, mut dsa) = if scheduled == 0 {
            // `execute_dummy_batch`: one decode request on dummy slots.
            (
                placeholder_kda(),
                Glm53DsaAttnLocalWorkletInput {
                    prefill_chunk_pairs: Vec::new(),
                    decode_kv_lens: vec![verify_width],
                    decode_graph_replay: false,
                },
            )
        } else {
            let (kda, dsa) = attention_inputs(&own_pairs, &group.decode_kv_lens, verify_width);
            (if kda_idle { placeholder_kda() } else { kda }, dsa)
        };
        if !dsa_cp.is_empty() {
            dsa = context_parallel_dsa(dsa_cp, rank, group, dsa, verify_width)?;
        }
        ranks.push(RankBatch {
            rows: scheduled.max(verify_width),
            routed_rows: scheduled,
            // vLLM's target logits: one row per prefill request plus every
            // verify row of a decode request (`num_reqs + num_draft_tokens`).
            logits_rows: group.prefill_chunk_pairs.len() as u32 + decode_tokens,
            kda,
            kda_idle,
            kda_rows: 0,
            kda_cp_segments,
            dsa,
        });
    }
    if ranks.iter().all(|rank| rank.logits_rows == 0) {
        return Err("an iteration must carry at least one token".into());
    }
    // Every rank picks a graph only when the busiest one fits a captured size;
    // the synced size is then the max, padded to its graph (`dp_utils.py`).
    // Otherwise every rank runs eager on its real rows.
    let busiest = ranks.iter().map(|rank| rank.rows).max().unwrap_or(1);
    if sorted_capture_sizes
        .last()
        .is_some_and(|&largest| busiest <= largest)
    {
        let padded = graph_padded_tokens(sorted_capture_sizes, busiest);
        ranks.iter_mut().for_each(|rank| rank.rows = padded);
    }
    // The ranks agree on one CUDA-graph mode (`coordinate_batch_across_dp`):
    // a full replay only when every rank holds a uniform decode batch.
    let full_graph = ranks
        .iter()
        .all(|rank| replays_full_graph(sorted_capture_sizes, busiest, &rank.dsa));
    for rank in &mut ranks {
        rank.dsa.decode_graph_replay = full_graph;
        rank.kda_rows = rank.rows - rank.kda_cp_segments.iter().sum::<u32>();
    }
    let kda_groups = if kda_tp_gpus > 1 {
        ranks
            .chunks(usize::from(kda_tp_gpus))
            .map(|members| {
                let working = || members.iter().filter(|rank| !rank.kda_idle);
                let kda_idle = working().next().is_none();
                KdaGroupBatch {
                    member_rows: members.iter().map(|rank| rank.kda_rows).collect(),
                    kda: if kda_idle {
                        placeholder_kda()
                    } else {
                        Glm53KdaAttnLocalWorkletInput {
                            prefill_sequence_lengths: working()
                                .flat_map(|rank| rank.kda.prefill_sequence_lengths.iter().copied())
                                .collect(),
                            decode_batch_size: working()
                                .map(|rank| rank.kda.decode_batch_size)
                                .sum(),
                        }
                    },
                    kda_idle,
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    let gathered_tokens = ranks
        .iter()
        .try_fold(0_u32, |sum, rank| sum.checked_add(rank.rows))
        .ok_or("gathered token sum overflows u32")?;
    let (dsa_cp, kda_cp) = context_parallel_traffic(dsa_cp, input, dp)?;
    Ok(NormalizedBatch {
        ranks,
        kda_groups,
        gathered_tokens,
        dsa_cp,
        kda_cp,
    })
}

/// Rank `rank`'s DSA input with the context-parallel chunks redistributed:
/// an owner's chunk leaves its DSA, every rank's segments join it. KDA and
/// every other sublayer keep the rank's own rows.
fn context_parallel_dsa(
    dsa_cp: &[DsaCpChunk],
    rank: usize,
    group: &crate::arch::contract::ArchGroupInput,
    own: Glm53DsaAttnLocalWorkletInput,
    verify_width: u32,
) -> std::result::Result<Glm53DsaAttnLocalWorkletInput, String> {
    let moved: Vec<usize> = dsa_cp
        .iter()
        .filter(|chunk| usize::from(chunk.owner) == rank)
        .map(|chunk| chunk.pair_index as usize)
        .collect();
    let pairs: Vec<(u32, u32)> = group
        .prefill_chunk_pairs
        .iter()
        .enumerate()
        .filter(|(index, _)| !moved.contains(index))
        .map(|(_, &pair)| pair)
        .collect();
    let segments: Vec<(u32, u32)> = dsa_cp
        .iter()
        .flat_map(|chunk| {
            chunk
                .segments
                .iter()
                .filter(|segment| usize::from(segment.rank) == rank)
                .map(|segment| (segment.prefix, segment.tokens))
        })
        .collect();
    if moved.is_empty() && segments.is_empty() {
        return Ok(own);
    }
    Ok(dsa_with_segments(
        &pairs,
        &segments,
        &group.decode_kv_lens,
        verify_width,
    ))
}

/// A rank's DSA input: its own chunks split the way vLLM's metadata does
/// ([`attention_inputs`]: a one-token extend runs as a decode), then the
/// context-parallel segments it runs, which stay prefill rows whatever their
/// length (a one-token segment is a slice of a prefill chunk, not a request
/// extending by one token).
fn dsa_with_segments(
    prefill_chunk_pairs: &[(u32, u32)],
    segments: &[(u32, u32)],
    decode_kv_lens: &[u32],
    verify_width: u32,
) -> Glm53DsaAttnLocalWorkletInput {
    let (_, mut dsa) = attention_inputs(prefill_chunk_pairs, decode_kv_lens, verify_width);
    dsa.prefill_chunk_pairs.extend_from_slice(segments);
    dsa
}

/// Check the chunks against `input` and total their traffic: the DSA
/// layers' (a whole-layer chunk's hidden rows are already on its segments'
/// ranks, so only a DSA-scope chunk scatters and gathers them) and the KDA
/// layers'.
fn context_parallel_traffic(
    dsa_cp: &[DsaCpChunk],
    input: &UnifiedArchInput,
    dp: usize,
) -> std::result::Result<(DsaCpTraffic, KdaCpTraffic), String> {
    let mut kda = KdaCpTraffic::default();
    if dsa_cp.is_empty() {
        return Ok((DsaCpTraffic::default(), kda));
    }
    let mut traffic = DsaCpTraffic {
        owner_peer_rows: Vec::new(),
        latent_rows: vec![0; dp],
        indexer_rows: vec![0; dp],
        broadcast_bytes: Vec::new(),
    };
    for (index, chunk) in dsa_cp.iter().enumerate() {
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
        if dsa_cp[..index]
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
            traffic.latent_rows[usize::from(segment.rank)] += segment.tokens;
            traffic.indexer_rows[usize::from(segment.rank)] +=
                indexer_entries(segment.prefix, segment.tokens);
        }
        if next != prefix + append {
            return Err(format!(
                "DSA context-parallel chunk {index}: segments cover {} of {append} tokens",
                next - prefix
            ));
        }
        if chunk.scope == DsaCpScope::Layer {
            kda.exchanges += 1;
            if chunk.segments.last().map(|segment| segment.rank) != Some(chunk.owner) {
                kda.returns += 1;
            }
            continue;
        }
        let peer_rows = match traffic
            .owner_peer_rows
            .iter_mut()
            .find(|(existing, _)| *existing == chunk.owner)
        {
            Some((_, rows)) => rows,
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
    Ok((traffic, kda))
}

fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::arch::contract::ArchGroupInput;
    use crate::timing::routing::RoutingDistribution;

    fn model_cfg() -> Glm53FlashModelCfg {
        config("glm53_flash")
    }

    fn config(name: &str) -> Glm53FlashModelCfg {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("model/config/{name}.json"));
        Glm53FlashModelCfg::from_json(&path).unwrap()
    }

    fn parallel(dp_size: u16) -> Glm53FlashDpAttnEpParallel {
        Glm53FlashDpAttnEpParallel::new(
            dp_size,
            131072,
            "NVIDIA B200".into(),
            Vec::new(),
            Default::default(),
        )
    }

    fn built(dp_size: u16) -> Glm53FlashDpAttnEpModel {
        built_for(&model_cfg(), dp_size)
    }

    fn built_for(model: &Glm53FlashModelCfg, dp_size: u16) -> Glm53FlashDpAttnEpModel {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        let configs = build_configs(model, &parallel(dp_size), &demand).unwrap();
        build("unified".into(), resolve_configs(&configs), &bridge).unwrap()
    }

    fn prefill(prefix: u32, append: u32) -> ArchGroupInput {
        ArchGroupInput {
            batch_tokens: append,
            prefill_tokens: append,
            decode_tokens: 0,
            prefill_chunk_pairs: vec![(prefix, append)],
            decode_kv_lens: Vec::new(),
            total_kv_len: 0,
        }
    }

    fn input(groups: Vec<ArchGroupInput>) -> UnifiedArchInput {
        UnifiedArchInput {
            redistributed_prefix_tokens: Vec::new(),
            tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(),
            groups,
            back_pass: None,
        }
    }

    #[test]
    fn rank_local_sublayers_are_tp1_and_experts_split_over_dp() {
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        let configs = build_configs(&model_cfg(), &parallel(8), &demand).unwrap();
        let resolved = resolve_configs(&configs);
        assert_eq!(configs.local.kda.num_heads.get(), 64);
        assert_eq!(configs.local.dsa.num_heads.get(), 64);
        assert_eq!(configs.local.dense_ffn.intermediate.get(), 12288);
        assert_eq!(configs.local.shared_expert.intermediate.get(), 2048);
        assert_eq!(configs.local.lm_head.n.get(), model_cfg().vocab_size);
        assert_eq!(configs.routed.len(), 8);
        assert_eq!(resolved.routed[0].fused_moe.num_local_experts.get(), 36);
        let Glm53FlashDispatchConfig::Fp8(dispatch) = &configs.dispatch else {
            panic!("the FP8 checkpoint dispatches FP8 activations");
        };
        assert_eq!(dispatch.hidden_dtype, DType::Fp8E4m3);
        assert_eq!((dispatch.num_gpus, dispatch.max_total_tokens), (8, 65536));
        assert!(build_configs(&model_cfg(), &parallel(1), &demand).is_err());
        assert!(build_configs(&model_cfg(), &parallel(5), &demand).is_err());
    }

    #[test]
    fn a_rank_checkpoints_at_the_tp1_hybrid_block() {
        // All 64 KDA heads on one rank: vLLM's TP1 block (the TP arch's
        // `hybrid_block_tokens` test pins TP4 to the logged 2176).
        assert_eq!(built(4).kv_cache_layout().engine.block_tokens, Some(8576));
    }

    #[test]
    fn kv_and_state_are_one_ranks_full_heads_not_replicated() {
        for dp in [4, 8] {
            let model = built(dp);
            let layout = model.kv_cache_layout();
            assert_eq!(layout.per_token_bytes(), 11 * (512 + 33));
            // The true state is (4 << 20) + 24576 * 3 * 2 bytes per layer.
            let kda = layout.parts.iter().find(|part| part.name == "kda").unwrap();
            assert_eq!(kda.bytes_per_entry, 34 * ((4 << 20) + 24576 * 3 * 2));
            assert_eq!(model.gpus_per_replica(), dp);
            assert_eq!(model.num_attn_dp_groups(), dp);
            assert_eq!(model.num_attn_shards(), 1);
        }
    }

    #[test]
    fn compiled_tree_has_a_fixed_slot_count() {
        for dp in [4_usize, 8] {
            let model = built(dp as u16);
            // Per rank: boundaries 2 + attention (KDA 12 / DSA 52) + FFN-local
            // (dense 5; MoE main-stream shared 5). MoE expert sections: two
            // copies of the routed chain (per rank router 2 + glue 1 + quant
            // 1, then dispatch + dp fused + combine), dp x 5 aux-stream shared
            // and dp combine glue. Prologue 2/rank, epilogue 4/rank.
            let chain = 4 * dp + 1 + dp + 1;
            let moe_global = 2 * chain + 5 * dp + dp;
            let kda_dense = dp * (2 + 12 + 5);
            let dsa_moe = dp * (2 + 52 + 5) + moe_global;
            let kda_moe = dp * (2 + 12 + 5) + moe_global;
            assert_eq!(
                model.n_slots,
                2 * dp + 2 * kda_dense + dsa_moe + kda_moe + 4 * dp
            );
            assert_eq!(model.cost_log_manifest().slots.len(), model.n_slots);
        }
    }

    /// The analyzer picks a location map by arch type and the exact set of
    /// non-communication locations, so EP4 and EP8 each need their own map.
    fn assert_maps_cover(model: &Glm53FlashModelCfg, arch: &str, locations: impl Fn(u16) -> usize) {
        use std::collections::BTreeSet;
        for dp in [4_u16, 8] {
            let model = built_for(model, dp);
            assert!(model.logs_decode_kv_lens());
            let actual: BTreeSet<String> = model
                .cost_log_manifest()
                .slots
                .into_iter()
                .filter(|slot| {
                    !matches!(
                        slot.kind.as_str(),
                        "all_gather"
                            | "reduce_scatter"
                            | "moe_ep_all_gather"
                            | "moe_ep_quantized_all_gather"
                            | "moe_ep_reduce_scatter"
                    )
                })
                .map(|slot| slot.name)
                .collect();
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("model/work/location_maps/{arch}_ep{dp}.json"));
            let map: serde_json::Value =
                serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
            assert_eq!(map["arch_types"], serde_json::json!([arch]));
            let mapped: BTreeSet<String> = map["locations"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["location"].as_str().unwrap().to_string())
                .collect();
            assert_eq!(actual, mapped, "EP{dp}");
            assert_eq!(mapped.len(), locations(dp));
        }
    }

    #[test]
    fn necessary_work_maps_cover_the_compiled_locations() {
        // The TP map's 146 less 8 per-rank input quants, plus per MoE kind
        // the dispatch quant and ranks 4..dp (the gather and scatter are
        // communication, which no map lists).
        assert_maps_cover(&model_cfg(), ARCH_KIND, |dp| {
            146 - 8 + 2 * (1 + usize::from(dp) - 4)
        });
    }

    #[test]
    fn nvfp4_maps_add_the_router_select_and_drop_the_shared_expert_quant() {
        // Per MoE kind: +1 vLLM top-k select, -2 BF16 shared-expert quants,
        // -1 scale transpose.
        assert_maps_cover(
            &config("glm53_flash_nvfp4"),
            "glm53_flash_vllm_nvfp4_dp_attn_ep_moe",
            |dp| 146 - 8 + 2 * (1 + usize::from(dp) - 4) - 4,
        );
    }

    #[test]
    fn nvfp4_dispatches_packed_fp4_after_a_vllm_top_k_select() {
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        let model = config("glm53_flash_nvfp4");
        let configs = build_configs(&model, &parallel(4), &demand).unwrap();
        let Glm53FlashDispatchConfig::Nvfp4(dispatch) = &configs.dispatch else {
            panic!("the NVFP4 checkpoint dispatches packed NVFP4 activations");
        };
        assert_eq!(dispatch.top_k.get(), model.num_experts_per_tok);
        assert!(configs.router_select.is_some());
        let resolved = resolve_configs(&configs);
        assert_eq!(
            resolved.routed[0].fused_moe.backends,
            ["flashinfer_trtllm_routed_sm100"]
        );
        assert_eq!(resolved.routed[0].fused_moe.routing_method, "deepseek_v3");
    }

    #[test]
    fn dp1_is_one_gpu_running_every_expert_in_one_mega_moe_launch() {
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        let model = config("glm53_flash_nvfp4");
        let mut single = parallel(1);
        single.expert_exchange = ExpertExchange::MegaMoe;
        let configs = build_configs(&model, &single, &demand).unwrap();
        assert_eq!(configs.mega_moe.as_ref().unwrap().ep_size, 1);
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let built = build("unified".into(), resolve_configs(&configs), &bridge).unwrap();
        assert_eq!(built.gpus_per_replica(), 1);
        // A one-partition worker sends no per-source-rank token counts.
        let mut batch = input(vec![prefill(0, 4096)]);
        batch.tokens_per_source_rank.clear();
        built.check_input(&batch).unwrap();
        for slot in &built.cost_log_manifest().slots {
            assert!(
                !slot.kind.starts_with("moe_ep_") && !slot.kind.starts_with("row_all_gather"),
                "{} ({}) is a collective",
                slot.name,
                slot.kind
            );
        }
        // Every other exchange is a collective, which one GPU does not run.
        for exchange in [ExpertExchange::MeasuredAllgather, ExpertExchange::FixedPattern] {
            let mut other = parallel(1);
            other.expert_exchange = exchange;
            let error = build_configs(&model, &other, &demand).unwrap_err();
            assert!(error.to_string().contains("DP 1"), "{error}");
        }
        single.dsa_context_parallel = true;
        let error = build_configs(&model, &single, &demand).unwrap_err();
        assert!(error.to_string().contains("dsa_context_parallel"), "{error}");
    }

    fn leaf_order(node: &CostNode, out: &mut Vec<usize>) {
        match node {
            CostNode::Leaf(slot) => out.push(*slot),
            CostNode::Sum(children)
            | CostNode::Max { children, .. }
            | CostNode::Parallel { children, .. } => {
                children.iter().for_each(|child| leaf_order(child, out))
            }
            CostNode::Scale { child, .. } | CostNode::Labeled { child, .. } => {
                leaf_order(child, out)
            }
        }
    }

    #[test]
    fn leaves_appear_in_slot_order_so_labels_match_eval_pushes() {
        let mut order = Vec::new();
        leaf_order(&built(4).cost_tree().root, &mut order);
        assert_eq!(order, (0..order.len()).collect::<Vec<_>>());
    }

    #[test]
    fn eager_batches_gather_ragged_rows_and_idle_ranks_run_one_dummy_token() {
        let batch = normalize_input(
            &input(vec![
                prefill(0, 8192),
                prefill(8192, 384),
                ArchGroupInput::default(),
                prefill(0, 100),
            ]),
            &[],
            4,
            1,
            131072,
            1,
            &[],
        )
        .unwrap();
        let rows: Vec<_> = batch.ranks.iter().map(|rank| rank.rows).collect();
        assert_eq!(rows, [8192, 384, 1, 100]);
        assert_eq!(batch.gathered_tokens, 8192 + 384 + 1 + 100);
        assert_eq!(batch.ranks[2].logits_rows, 0);
        assert_eq!(batch.ranks[2].dsa.decode_kv_lens, [1]);
        assert_eq!(batch.ranks[1].dsa.prefill_chunk_pairs, [(8192, 384)]);
    }

    /// Catches the mega MoE routing CUDA-graph padding or an idle rank's
    /// dummy batch: those rows enter the layer but vLLM routes them nowhere.
    #[test]
    fn routed_rows_are_the_scheduled_tokens_only() {
        let groups = || {
            vec![
                prefill(0, 3),
                prefill(0, 17),
                ArchGroupInput::default(),
                prefill(0, 1),
            ]
        };
        let graph = normalize_input(&input(groups()), &[], 4, 1, 131072, 1, &[1, 2, 4, 8, 16, 24])
            .unwrap();
        let eager = normalize_input(&input(groups()), &[], 4, 1, 131072, 1, &[]).unwrap();
        for batch in [&graph, &eager] {
            let routed: Vec<_> = batch.ranks.iter().map(|rank| rank.routed_rows).collect();
            assert_eq!(routed, [3, 17, 0, 1]);
        }
        assert!(graph.ranks.iter().all(|rank| rank.rows == 24));
        assert_eq!(eager.ranks[2].rows, 1);
    }

    /// Catches the mega MoE exchange leaving a dispatch, combine, routed or
    /// shared-expert leaf beside its one launch per MoE layer group, or building on
    /// the FP8 checkpoint it cannot run.
    #[test]
    fn mega_moe_exchange_is_one_launch_per_moe_layer() {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let model = config("glm53_flash_nvfp4");
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        let mut par = parallel(8);
        par.expert_exchange = ExpertExchange::MegaMoe;
        par.moe_combine_add_in_mhc_post = true;
        let configs = build_configs(&model, &par, &demand).unwrap();
        let mega = configs.mega_moe.as_ref().unwrap();
        assert_eq!((mega.ep_size, mega.top_k), (8, model.num_experts_per_tok));
        assert!(configs.fixed_exchange.is_none());
        // The kernel returns routed + shared: no add for the boundary to fold.
        assert!(configs.mhc_post_addend.is_none());
        let built = build("unified".into(), resolve_configs(&configs), &bridge).unwrap();
        let kinds: Vec<String> =
            built.cost_log_manifest().slots.into_iter().map(|slot| slot.kind).collect();
        // One launch per MoE layer group (the groups fold repeated layers).
        let moe_groups = built.groups.iter().filter(|g| matches!(g.ffn, Ffn::Moe(_))).count();
        assert_eq!(kinds.iter().filter(|kind| *kind == "mega_moe").count(), moe_groups);
        assert!(!kinds.iter().any(|kind| kind.starts_with("moe_ep_") || kind.contains("fused_moe")));
        assert!(build_configs(&model_cfg(), &par, &demand).is_err());
    }

    /// Catches a per-rank token grid that stays at 8192 when a worker runs
    /// larger steps (a 16,384-token rank priced at the 8,192-token edge).
    #[test]
    fn rank_token_budget_sets_the_top_of_every_per_rank_token_grid() {
        let model = config("glm53_flash_nvfp4");
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        let mut par = parallel(8);
        par.expert_exchange = ExpertExchange::MegaMoe;
        let default = build_configs(&model, &par, &demand).unwrap();
        assert_eq!(default.mega_moe.as_ref().unwrap().max_tokens_per_rank, 8192);
        par.rank_token_budget = 16384;
        let wide = build_configs(&model, &par, &demand).unwrap();
        assert_eq!(wide.mega_moe.as_ref().unwrap().max_tokens_per_rank, 16384);
        let mut fp8 = parallel(8);
        fp8.rank_token_budget = 16384;
        let fp8 = build_configs(&model_cfg(), &fp8, &demand).unwrap();
        let Glm53FlashDispatchConfig::Fp8(dispatch) = &fp8.dispatch else {
            panic!("the FP8 checkpoint dispatches FP8 activations");
        };
        assert_eq!(dispatch.max_total_tokens, 16384 * 8);
    }

    #[test]
    fn graph_sized_batches_pad_every_rank_to_the_busiest_ranks_graph() {
        let sizes = [1, 2, 4, 8, 16, 24, 32];
        let fits = normalize_input(
            &input(vec![
                prefill(0, 3),
                prefill(0, 17),
                ArchGroupInput::default(),
                prefill(0, 1),
            ]),
            &[],
            4,
            1,
            131072,
            1,
            &sizes,
        )
        .unwrap();
        assert!(fits.ranks.iter().all(|rank| rank.rows == 24));
        assert_eq!(fits.gathered_tokens, 96);
        // One rank above the largest graph: everyone runs eager, unpadded.
        let eager = normalize_input(
            &input(vec![
                prefill(0, 3),
                prefill(0, 40),
                ArchGroupInput::default(),
                prefill(0, 1),
            ]),
            &[],
            4,
            1,
            131072,
            1,
            &sizes,
        )
        .unwrap();
        let rows: Vec<_> = eager.ranks.iter().map(|rank| rank.rows).collect();
        assert_eq!(rows, [3, 40, 1, 1]);
    }

    /// Regression (dpp/agentx/mbt8192_c512): a fresh 13,696-token prompt
    /// chunked to `(2, 1)` by a spent token budget beside 8-row verifies runs
    /// as a decode, billed one verify group; its context is billed at least
    /// `verify_width` keys, so the DSA worklet (decode_next_n 8) accepts it.
    #[test]
    fn a_short_append_under_a_verify_is_billed_at_least_the_verify_width() {
        let verify = ArchGroupInput {
            batch_tokens: 8 + 1,
            prefill_tokens: 1,
            decode_tokens: 8,
            prefill_chunk_pairs: vec![(2, 1)],
            decode_kv_lens: vec![100],
            total_kv_len: 0,
        };
        let batch = normalize_input(
            &input(vec![
                verify,
                prefill(0, 8),
                prefill(500, 1),
                prefill(0, 8),
            ]),
            &[],
            4,
            1,
            131072,
            8,
            &[],
        )
        .unwrap();
        assert_eq!(batch.ranks[0].dsa.decode_kv_lens, [100, 8]);
        assert!(batch.ranks[0].dsa.prefill_chunk_pairs.is_empty());
        // A long-context append keeps its own context.
        assert_eq!(batch.ranks[2].dsa.decode_kv_lens, [501]);
        assert!(batch
            .ranks
            .iter()
            .flat_map(|rank| &rank.dsa.decode_kv_lens)
            .all(|&kv| kv >= 8));
        // The same probe path (`dsa_with_segments`) clamps too.
        let dsa = dsa_with_segments(&[(2, 1)], &[], &[], 8);
        assert_eq!(dsa.decode_kv_lens, [8]);
        // Without a verify the context is unchanged.
        let plain = dsa_with_segments(&[(2, 1)], &[], &[], 1);
        assert_eq!(plain.decode_kv_lens, [3]);
    }

    #[test]
    fn inconsistent_or_empty_inputs_are_rejected() {
        let mut bad = input(vec![
            prefill(0, 8),
            prefill(0, 8),
            prefill(0, 8),
            prefill(0, 8),
        ]);
        bad.tokens_per_source_rank[1] = 7;
        assert!(normalize_input(&bad, &[], 4, 1, 131072, 1, &[]).is_err());
        let empty = input(vec![ArchGroupInput::default(); 4]);
        assert!(normalize_input(&empty, &[], 4, 1, 131072, 1, &[]).is_err());
        let three = input(vec![prefill(0, 8); 3]);
        assert!(normalize_input(&three, &[], 4, 1, 131072, 1, &[]).is_err());
        let long = input(vec![
            prefill(131000, 100),
            prefill(0, 8),
            prefill(0, 8),
            prefill(0, 8),
        ]);
        assert!(normalize_input(&long, &[], 4, 1, 131072, 1, &[]).is_err());
    }

    #[test]
    fn every_dp_size_accepts_mixed_ragged_iterations() {
        for dp in [4_u16, 8] {
            let model = built(dp);
            let mut groups = vec![ArchGroupInput::default(); usize::from(dp)];
            groups[0] = prefill(0, 4096);
            groups[1] = ArchGroupInput {
                batch_tokens: 3,
                prefill_tokens: 0,
                decode_tokens: 3,
                prefill_chunk_pairs: Vec::new(),
                decode_kv_lens: vec![10, 20, 30],
                total_kv_len: 60,
            };
            let batch = input(groups);
            model.check_input(&batch).unwrap();
        }
    }

    fn built_cp(dp_size: u16, context_parallel: bool) -> Glm53FlashDpAttnEpModel {
        let mut parallel = parallel(dp_size);
        parallel.dsa_context_parallel = context_parallel;
        built_with(parallel)
    }

    fn built_with(parallel: Glm53FlashDpAttnEpParallel) -> Glm53FlashDpAttnEpModel {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        let configs = build_configs(&model_cfg(), &parallel, &demand).unwrap();
        build("unified".into(), resolve_configs(&configs), &bridge).unwrap()
    }

    /// DSA context parallel at `dp_size` ranks, KDA TP over `kda_tp_gpus`,
    /// with or without the whole-layer shape.
    fn built_layer_cp(dp_size: u16, kda_tp_gpus: u16, layer: bool) -> Glm53FlashDpAttnEpModel {
        let mut parallel = parallel(dp_size);
        parallel.dsa_context_parallel = true;
        parallel.layer_context_parallel = layer;
        parallel.kda_tp_gpus = kda_tp_gpus;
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
        let off = built_cp(8, false);
        let on = built_cp(8, true);
        // Off is the plain build.
        assert_eq!(
            serde_json::to_string(&off.cost_log_manifest()).unwrap(),
            serde_json::to_string(&built(8).cost_log_manifest()).unwrap()
        );
        assert!(off.dsa_context_parallel().is_none());
        // Per DSA layer group: a second copy of the rank leaves (2 + 52 + 5
        // per rank) and the 4 collectives; one broadcast for the model.
        let dsa_groups = on
            .groups
            .iter()
            .filter(|group| matches!(group.attn, Attention::Dsa(_)))
            .count();
        assert!(dsa_groups > 0);
        assert_eq!(
            on.n_slots,
            off.n_slots + dsa_groups * (8 * (2 + 52 + 5) + 4) + 1
        );
        let kinds: Vec<String> = on
            .cost_log_manifest()
            .slots
            .into_iter()
            .filter(|slot| slot.name.contains("dsa_cp_"))
            .map(|slot| format!("{} {}", slot.name.rsplit('.').next().unwrap(), slot.kind))
            .collect();
        assert_eq!(kinds.len(), 4 * dsa_groups + 1);
        assert_eq!(kinds[0], "dsa_cp_prefix_broadcast nccl_broadcast");
        assert_eq!(
            kinds[1..5],
            [
                "dsa_cp_hidden_scatter row_scatter_gather",
                "dsa_cp_kv_latent_all_gather row_all_gather",
                "dsa_cp_kv_indexer_all_gather row_all_gather",
                "dsa_cp_output_gather row_scatter_gather",
            ]
        );
        // A peer copies the DSA parts only.
        let facts = on.dsa_context_parallel().unwrap();
        assert_eq!(facts.ranks, 8);
        let parts: Vec<&str> = facts
            .copy_layout
            .parts
            .iter()
            .map(|part| part.name)
            .collect();
        assert_eq!(parts, ["mla", "indexer", "kpool_tail"]);
        assert_eq!(facts.copy_layout.per_token_bytes(), 11 * (512 + 33));
    }

    #[test]
    fn a_context_parallel_chunk_moves_only_its_dsa_and_totals_its_traffic() {
        let decode = |kv_lens: &[u32]| ArchGroupInput {
            batch_tokens: kv_lens.len() as u32,
            prefill_tokens: 0,
            decode_tokens: kv_lens.len() as u32,
            prefill_chunk_pairs: Vec::new(),
            decode_kv_lens: kv_lens.to_vec(),
            total_kv_len: 0,
        };
        let mut groups = vec![ArchGroupInput::default(); 4];
        groups[1] = ArchGroupInput {
            batch_tokens: 4096 + 64,
            prefill_tokens: 4096 + 64,
            decode_tokens: 0,
            prefill_chunk_pairs: vec![(8192, 4096), (0, 64)],
            decode_kv_lens: Vec::new(),
            total_kv_len: 0,
        };
        groups[2] = decode(&[5000]);
        let batch = input(groups);
        // Split over ranks 0..3: 1000, 1000, 1000, 1096 tokens.
        let chunk = DsaCpChunk {
            owner: 1,
            pair_index: 0,
            segments: vec![
                segment(0, 8192, 1000),
                segment(1, 9192, 1000),
                segment(2, 10192, 1000),
                segment(3, 11192, 1096),
            ],
            broadcast_prefix_tokens: 8192,
            scope: DsaCpScope::Dsa,
        };
        let plain = normalize_input(&batch, &[], 4, 1, 131072, 1, &[]).unwrap();
        let cp = normalize_input(&batch, &[chunk.clone()], 4, 1, 131072, 1, &[]).unwrap();
        for rank in 0..4 {
            // KDA, rows and logits stay on the owner.
            assert_eq!(cp.ranks[rank].rows, plain.ranks[rank].rows);
            assert_eq!(cp.ranks[rank].logits_rows, plain.ranks[rank].logits_rows);
            assert_eq!(
                cp.ranks[rank].kda.prefill_sequence_lengths,
                plain.ranks[rank].kda.prefill_sequence_lengths
            );
            assert_eq!(
                cp.ranks[rank].kda.decode_batch_size,
                plain.ranks[rank].kda.decode_batch_size
            );
        }
        assert_eq!(cp.gathered_tokens, plain.gathered_tokens);
        // DSA: the owner keeps its other chunk and gains its own segment;
        // every rank runs its segment beside its own work.
        assert_eq!(
            cp.ranks[1].dsa.prefill_chunk_pairs,
            vec![(0, 64), (9192, 1000)]
        );
        assert_eq!(cp.ranks[0].dsa.prefill_chunk_pairs, vec![(8192, 1000)]);
        assert_eq!(cp.ranks[2].dsa.prefill_chunk_pairs, vec![(10192, 1000)]);
        assert_eq!(cp.ranks[2].dsa.decode_kv_lens, vec![5000]);
        assert_eq!(cp.ranks[3].dsa.prefill_chunk_pairs, vec![(11192, 1096)]);
        // Traffic: the owner exchanges with ranks 0, 2, 3 (peers in rank order).
        assert_eq!(cp.dsa_cp.owner_peer_rows, vec![(1, vec![1000, 1000, 1096])]);
        assert_eq!(cp.dsa_cp.latent_rows, vec![1000, 1000, 1000, 1096]);
        assert_eq!(cp.dsa_cp.indexer_rows, vec![250, 250, 250, 274]);
        assert!(plain.dsa_cp.is_empty());

        // Segments must tile the chunk.
        let mut gap = chunk.clone();
        gap.segments[1].prefix += 1;
        assert!(normalize_input(&batch, &[gap], 4, 1, 131072, 1, &[]).is_err());
        let mut short = chunk.clone();
        short.segments.pop();
        assert!(normalize_input(&batch, &[short], 4, 1, 131072, 1, &[]).is_err());
        let mut missing = chunk;
        missing.pair_index = 2;
        assert!(normalize_input(&batch, &[missing], 4, 1, 131072, 1, &[]).is_err());
    }

    #[test]
    fn a_one_token_segment_stays_a_prefill_row() {
        // A water-filled split can hand a rank one token near the start of a
        // fresh prompt; vLLM's one-token-extend-as-decode rule must not turn
        // that slice into a decode (here context 4, short of the 8 verify
        // rows a decode presents).
        let mut groups = vec![ArchGroupInput::default(); 2];
        groups[0] = ArchGroupInput {
            batch_tokens: 300,
            prefill_tokens: 300,
            decode_tokens: 0,
            prefill_chunk_pairs: vec![(0, 300)],
            decode_kv_lens: Vec::new(),
            total_kv_len: 0,
        };
        let batch = input(groups);
        let chunk = DsaCpChunk {
            owner: 0,
            pair_index: 0,
            segments: vec![segment(0, 0, 3), segment(1, 3, 297)],
            broadcast_prefix_tokens: 0,
            scope: DsaCpScope::Dsa,
        };
        let one = DsaCpChunk {
            segments: vec![segment(0, 0, 3), segment(1, 3, 1)],
            ..chunk.clone()
        };
        let cp = normalize_input(&batch, &[chunk], 2, 1, 131072, 1, &[]).unwrap();
        assert_eq!(cp.ranks[1].dsa.prefill_chunk_pairs, vec![(3, 297)]);
        let mut groups = vec![ArchGroupInput::default(); 2];
        groups[0] = ArchGroupInput {
            batch_tokens: 4,
            prefill_tokens: 4,
            decode_tokens: 0,
            prefill_chunk_pairs: vec![(0, 4)],
            decode_kv_lens: Vec::new(),
            total_kv_len: 0,
        };
        let cp = normalize_input(&input(groups), &[one], 2, 1, 131072, 1, &[]).unwrap();
        assert_eq!(cp.ranks[1].dsa.prefill_chunk_pairs, vec![(3, 1)]);
        assert!(cp.ranks[1].dsa.decode_kv_lens.is_empty());
        // The worklet accepts the one-token prefill (the enumerating test
        // bridge prices nothing; this checks the input is valid).
        built_cp(2, true).dsa_rank_time_ms(&[], &[(3, 1)], &[]);
    }

    /// Owner 1 holds a long chunk (8192 + 4096) and a short one; rank 2
    /// decodes; the long chunk splits 1000/1000/1000/1096 over ranks 0..3.
    fn layer_cp_batch(scope: DsaCpScope) -> (UnifiedArchInput, DsaCpChunk) {
        let mut groups = vec![ArchGroupInput::default(); 4];
        groups[1] = ArchGroupInput {
            batch_tokens: 4096 + 64,
            prefill_tokens: 4096 + 64,
            decode_tokens: 0,
            prefill_chunk_pairs: vec![(8192, 4096), (0, 64)],
            decode_kv_lens: Vec::new(),
            total_kv_len: 0,
        };
        groups[2] = ArchGroupInput {
            batch_tokens: 1,
            prefill_tokens: 0,
            decode_tokens: 1,
            prefill_chunk_pairs: Vec::new(),
            decode_kv_lens: vec![5000],
            total_kv_len: 0,
        };
        let chunk = DsaCpChunk {
            owner: 1,
            pair_index: 0,
            segments: vec![
                segment(0, 8192, 1000),
                segment(1, 9192, 1000),
                segment(2, 10192, 1000),
                segment(3, 11192, 1096),
            ],
            broadcast_prefix_tokens: 8192,
            scope,
        };
        (input(groups), chunk)
    }

    #[test]
    fn a_whole_layer_chunk_moves_its_rows_and_kda_to_its_segments() {
        let (batch, chunk) = layer_cp_batch(DsaCpScope::Layer);
        let dsa_scope = DsaCpChunk {
            scope: DsaCpScope::Dsa,
            ..chunk.clone()
        };
        let plain = normalize_input(&batch, &[], 4, 1, 131072, 1, &[]).unwrap();
        let dsa = normalize_input(&batch, &[dsa_scope], 4, 1, 131072, 1, &[]).unwrap();
        let layer = normalize_input(&batch, &[chunk.clone()], 4, 1, 131072, 1, &[]).unwrap();
        // Rows follow the segments: the owner keeps its short chunk and runs
        // its segment; every other rank adds its segment to its own rows.
        let rows: Vec<u32> = layer.ranks.iter().map(|rank| rank.rows).collect();
        assert_eq!(rows, [1000, 64 + 1000, 1 + 1000, 1096]);
        assert_eq!(layer.gathered_tokens, 4096 + 64 + 1);
        assert_eq!(
            layer.gathered_tokens,
            rows.iter().sum::<u32>(),
            "the MoE gathers every rank's rows"
        );
        // The logits row stays with the owner.
        for rank in 0..4 {
            assert_eq!(layer.ranks[rank].logits_rows, plain.ranks[rank].logits_rows);
        }
        // KDA: the owner's own KDA drops the chunk; each rank runs its segment
        // as whole-layer work; rank 0 has nothing else, so its own KDA idles.
        assert_eq!(layer.ranks[1].kda.prefill_sequence_lengths, vec![64]);
        assert!(!layer.ranks[1].kda_idle);
        assert!(layer.ranks[0].kda_idle);
        assert_eq!(layer.ranks[2].kda.decode_batch_size, 1);
        let segments: Vec<&[u32]> = layer
            .ranks
            .iter()
            .map(|rank| rank.kda_cp_segments.as_slice())
            .collect();
        assert_eq!(segments, [&[1000][..], &[1000], &[1000], &[1096]]);
        assert!(dsa.ranks.iter().all(|rank| rank.kda_cp_segments.is_empty()));
        // DSA runs the same segments under either scope, with the same KV
        // all-gathers, but no hidden scatter/gather: the rows are already there.
        for rank in 0..4 {
            assert_eq!(
                layer.ranks[rank].dsa.prefill_chunk_pairs,
                dsa.ranks[rank].dsa.prefill_chunk_pairs
            );
        }
        assert_eq!(layer.dsa_cp.latent_rows, dsa.dsa_cp.latent_rows);
        assert_eq!(layer.dsa_cp.indexer_rows, dsa.dsa_cp.indexer_rows);
        assert!(layer.dsa_cp.owner_peer_rows.is_empty());
        assert!(!layer.dsa_cp.is_empty());
        // One state exchange per KDA layer; the last segment (rank 3) is not
        // the owner's, so the final state returns.
        assert_eq!(
            layer.kda_cp,
            KdaCpTraffic {
                exchanges: 1,
                returns: 1
            }
        );
        assert_eq!(dsa.kda_cp, KdaCpTraffic::default());
        let mut ends_on_owner = chunk;
        ends_on_owner.segments.truncate(2);
        ends_on_owner.segments[1].tokens = 3096;
        let owner_last = normalize_input(&batch, &[ends_on_owner], 4, 1, 131072, 1, &[]).unwrap();
        assert_eq!(
            owner_last.kda_cp,
            KdaCpTraffic {
                exchanges: 1,
                returns: 0
            }
        );
    }

    #[test]
    fn a_kda_group_of_whole_layer_segments_alone_idles_its_tensor_parallel_kda() {
        // Owner 1's only work is the chunk and rank 0 is otherwise empty: the
        // KDA group {0, 1} has no TP work and gathers no rows.
        let (mut batch, chunk) = layer_cp_batch(DsaCpScope::Layer);
        batch.groups[1].prefill_chunk_pairs.pop();
        batch.groups[1].prefill_tokens = 4096;
        batch.groups[1].batch_tokens = 4096;
        batch.tokens_per_source_rank[1] = 4096;
        let layer = normalize_input(&batch, &[chunk], 4, 2, 131072, 1, &[]).unwrap();
        assert!(layer.kda_groups[0].kda_idle);
        assert_eq!(layer.kda_groups[0].member_rows, vec![0, 0]);
        assert!(!layer.kda_groups[1].kda_idle);
        assert_eq!(layer.kda_groups[1].member_rows, vec![1, 0]);
        assert_eq!(layer.kda_groups[1].kda.decode_batch_size, 1);
    }

    #[test]
    fn the_layer_shape_adds_segment_kda_passes_and_the_state_exchange_and_return() {
        let dsa_only = built_layer_cp(8, 1, false);
        let layer = built_layer_cp(8, 1, true);
        assert!(!dsa_only.dsa_context_parallel().unwrap().layer_scope);
        assert!(layer.dsa_context_parallel().unwrap().layer_scope);
        let leaves = |model: &Glm53FlashDpAttnEpModel| -> Vec<String> {
            model
                .cost_log_manifest()
                .slots
                .into_iter()
                .filter(|slot| slot.name.contains(".kda_cp"))
                .map(|slot| format!("{} {}", slot.name.rsplit('.').next().unwrap(), slot.kind))
                .collect()
        };
        assert!(leaves(&dsa_only).is_empty());
        let leaves = leaves(&layer);
        let kda_groups = layer
            .groups
            .iter()
            .filter(|group| matches!(group.attn, Attention::Kda(_)))
            .count();
        assert!(kda_groups > 0);
        let count = |entry: &str| leaves.iter().filter(|leaf| *leaf == entry).count();
        // Per KDA layer group: on each of the 8 ranks the main pass (inside
        // the TP1 layer) and the map and correction passes; once per group
        // the exchange and the return.
        for pass in [
            "chunk_prefill",
            "chunk_prefill_map",
            "chunk_prefill_correction",
        ] {
            assert_eq!(
                count(&format!("{pass} kda_chunk_prefill")),
                8 * kda_groups,
                "{pass}"
            );
        }
        assert_eq!(
            count("kda_cp_state_exchange kda_cp_state_exchange"),
            kda_groups
        );
        assert_eq!(count("kda_cp_state_return p2p_intra"), kda_groups);
        // The segments run every head (no KDA TP inside a segment), the
        // exchange scans every head of one request's state.
        let manifest = layer.cost_log_manifest();
        let exchange = manifest
            .slots
            .iter()
            .find(|slot| slot.name.ends_with("kda_cp_state_exchange"))
            .unwrap();
        assert_eq!(exchange.kernel_config["num_gpus"], serde_json::json!(8));
        // A layer-off model refuses whole-layer chunks.
        let (batch, chunk) = layer_cp_batch(DsaCpScope::Layer);
        assert!(built_layer_cp(4, 1, false)
            .check_input_with(&batch, &[chunk.clone()])
            .is_err());
        built_layer_cp(4, 1, true)
            .check_input_with(&batch, &[chunk])
            .unwrap();
        // And the shape needs the DSA one.
        let mut parallel = parallel(8);
        parallel.layer_context_parallel = true;
        let demand = ExpertDemand::popularity(&RoutingDistribution::uniform(288), 42);
        assert!(build_configs(&model_cfg(), &parallel, &demand).is_err());
    }

    /// Eval walks the compiled slots in order with and without whole-layer
    /// chunks, under plain DP attention and KDA TP: the segment passes see
    /// the segment, the exchange 64 heads, the return one request's state.
    #[test]
    fn the_layer_shape_evaluates_every_slot_in_compile_order() {
        for kda_tp in [1, 2] {
            let model = built_layer_cp(4, kda_tp, true);
            let (batch, chunk) = layer_cp_batch(DsaCpScope::Layer);
            let dsa_scope = DsaCpChunk {
                scope: DsaCpScope::Dsa,
                ..chunk.clone()
            };
            for chunks in [vec![], vec![dsa_scope], vec![chunk]] {
                let layer = chunks.iter().any(|c| c.scope == DsaCpScope::Layer);
                let mut slots = vec![LeafMetrics::ZERO; model.n_slots];
                let mut inputs = Vec::new();
                let mut ev = Evaluator::with_inputs(&mut slots, &mut inputs);
                model.eval_into(&batch, &chunks, &mut ev);
                assert_eq!(ev.filled(), model.n_slots, "kda_tp {kda_tp}");
                drop(ev);
                let manifest = model.cost_log_manifest();
                let input_of = |suffix: &str| {
                    let slot = manifest
                        .slots
                        .iter()
                        .position(|slot| slot.name.ends_with(suffix))
                        .unwrap();
                    serde_json::to_value(&inputs[slot]).unwrap()
                };
                let text = |suffix: &str| input_of(suffix).to_string();
                if layer {
                    // Rank 0's first group: its 1000-token segment.
                    assert!(text("kda_cp.kda.chunk_prefill_map").contains("1000"));
                    assert!(text("kda_cp_state_exchange").contains("64"));
                    assert!(
                        text("kda_cp_state_return").contains(&(64u64 * 128 * 128 * 4).to_string())
                            || text("kda_cp_state_return")
                                .contains(&(64u64 * 128 * 128 * 2).to_string())
                    );
                }
            }
        }
    }
}
