//! The DP-attention deployment parameters and the kernel sets it runs with.

use crate::contract::{ArchGroupInput, SpeculativeArchInput, UnifiedArchInput};
use crate::unison::model::expert_exchange::ExpertExchange;
use crate::unison::model::glm53_flash_config;
use crate::unison::model::glm53_flash_config::SHARED_EXPERTS_STREAM_OVERLAP;
use crate::unison::model::glm53_flash_config::SSENGINE_PREFILL_KERNELS;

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
    pub kernel_path: glm53_flash_config::Glm53FlashKernelPath,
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
    /// [`Glm53FlashDflash2Kernels`]: crate::unison::model::glm53_flash_dp_ep::config::Glm53FlashDflash2Kernels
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
        kernel_path: glm53_flash_config::Glm53FlashKernelPath,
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

/// The KV parts a DSA context-parallel peer copies.
pub(crate) const DSA_COPY_PARTS: [&str; 3] = ["mla", "indexer", "kpool_tail"];

/// The kernels a GLM-5.3-Flash NVFP4 DFlash2 graph runs where its worklets
/// take a backend choice. Each arch fixes its own set: [`VLLM_FORK_KERNELS`]
/// here, the design's in [`DESIGN_KERNELS`]. A run config's `backends` map still overrides any role.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Glm53FlashDflash2Kernels {
    /// The MoE router gate GEMM (`moe.router.gate`).
    pub router_gate: &'static [&'static str],
    /// KDA chunked prefill (`kda.chunk_prefill`).
    pub kda_chunk_prefill: &'static [&'static str],
    /// KDA short causal conv over prefill tokens (`kda.short_conv_prefill`).
    pub kda_conv_prefill: &'static [&'static str],
    /// KDA `in_proj` and `o_proj`.
    pub kda_in_out_proj: &'static [&'static str],
    /// KDA RecoverSSM conv + verify (`kda.recoverssm_conv_verify`).
    pub kda_conv_verify: &'static [&'static str],
    /// KDA RecoverSSM commit (`kda_recoverssm_commit_group*`).
    pub kda_commit: &'static [&'static str],
    /// The routed experts (`moe.routed_rank*.fused_moe`).
    pub routed_moe: &'static [&'static str],
    /// DSA decode top-k (`dsa.indexer.topk_decode`).
    pub dsa_topk_decode: &'static [&'static str],
    /// DSA prefill top-k (`dsa.indexer.topk_prefill`).
    pub dsa_topk_prefill: &'static [&'static str],
    /// The mHC post + pre boundary between sublayers (`*mhc_post_pre`,
    /// `mhc_fused_post_pre_rms_norm`).
    pub mhc_post_pre: &'static [&'static str],
    /// The after-MoE boundary that also sums the shared + routed outputs
    /// (`attn_mhc_sum_post_pre` and the terminal post after an MoE layer,
    /// `mhc_fused_sum_post_pre_rms_norm`), under `moe_combine_add_in_mhc_post`.
    pub mhc_sum_post_pre: &'static [&'static str],
    /// The DSA glue launches of the fork's launch list (`dsa.glue.*`).
    pub dsa_fork_glue: &'static [&'static str],
    /// `Parallel{overlap}` of the aux-stream shared expert against the routed
    /// chain (`Glm53FlashDpAttnEpParallel::moe_shared_overlap`): one scalar
    /// per kernel set, fitted by `model/fit_glm53_flash_moe_shared_overlap.py`
    /// to the time the shared expert adds to that set's measured MoE block.
    pub moe_shared_overlap: f32,
}

/// What the vLLM fork (79838a5a, the DFlash2 serving fork) calls; the source
/// line is beside each field.
pub const VLLM_FORK_KERNELS: Glm53FlashDflash2Kernels = Glm53FlashDflash2Kernels {
    // `glm5next/nvidia/model.py:181` `self.gate = GateLinear(...)`: the CuTe
    // `ll_bf16_gemm` up to 16 tokens, `torch.mm` above
    // (`fused_moe/router/gate_linear.py:177-221`); the 2026-09 TP4 capture
    // shows `cute_dsl_ll_bf16_dotprod`.
    router_gate: &["vllm_gate_linear"],
    // `glm5next/nvidia/kda.py:539` `chunk_kda_with_fused_gate`, FLA's Triton
    // chunk KDA (`chunk_kda_scaled_dot_kkt_fwd_kernel_*` in the capture).
    kda_chunk_prefill: &["vllm_triton"],
    // `glm5next/nvidia/kda.py:456` `causal_conv1d_fn` from
    // `mamba/ops/causal_conv1d.py`, Triton (`_causal_conv1d_fwd_kernel`).
    kda_conv_prefill: &["vllm_triton"],
    // `ReplicatedLinear` / `RowParallelLinear` at TP1: torch's linear.
    kda_in_out_proj: &["torch_linear_vllm"],
    // `kda.py` `recoverssm_backend = "cute"` on B200 with a bf16 state.
    kda_conv_verify: crate::unison::model::glm53_flash_config::RECOVERSSM_CUTE_BACKENDS,
    kda_commit: crate::unison::model::glm53_flash_config::RECOVERSSM_CUTE_BACKENDS,
    // The ModelOpt NVFP4 MoE on SM100: FlashInfer's TRT-LLM routed kernel.
    routed_moe: &["flashinfer_trtllm_routed_sm100"],
    // `persistent_topk` (vLLM's "auto" top-k chain).
    dsa_topk_decode: &["vllm_cuda"],
    // vLLM's `top_k_per_row_prefill` (the TP arch's `TOPK_PREFILL_BACKENDS`).
    dsa_topk_prefill: &["vllm_cuda"],
    // `glm5next/common/model.py:405-408` `MHCFusedPostPreOp`, vLLM's TileLang
    // mHC kernels. The add into the post is not a fork path; its TileLang
    // addend variant is the nearest.
    mhc_post_pre: &["vllm_tilelang"],
    mhc_sum_post_pre: &["vllm_tilelang_post_addend"],
    // Eager torch ops: `common/attention.py:318`, `nvidia/sparse_indexer.py:291,
    // 563, 719, 746`, `common/sparse_indexer.py:114`.
    dsa_fork_glue: &["torch_vllm"],
    // The fork's MoE block on 8x B200 (EP8, NCCL all-gatherv / reduce-scatterv,
    // shared expert uncapped): block with the aux-stream shared expert minus
    // block without it, 8.3 / 8.1 / 9.6 / 17.3 us at 8 / 32 / 128 / 256 rows
    // per rank (Slurm 21674). Fitted in
    // `model/fit_glm53_flash_moe_shared_overlap.py` to the leaves' routed chain
    // and shared expert; residual -0.7 / +1.9 / +2.2 / -2.8 us.
    moe_shared_overlap: 0.9457,
};

/// The verify batch as the target sees it: prefill chunks unchanged, and each
/// decode request as one entry at its final KV length that presents the
/// target's verify width of query rows.
pub(crate) fn verify_batch(input: &SpeculativeArchInput) -> UnifiedArchInput {
    UnifiedArchInput {
        redistributed_prefix_tokens: Vec::new(),
        groups: input
            .groups
            .iter()
            .map(|group| ArchGroupInput {
                batch_tokens: group.batch_tokens,
                prefill_tokens: group.prefill_tokens,
                decode_tokens: group.decode_tokens,
                prefill_chunk_pairs: group.prefill_chunk_pairs.clone(),
                decode_kv_lens: group.decode_requests.iter().map(|d| d.kv_len).collect(),
                total_kv_len: group.total_kv_len,
            })
            .collect(),
        tokens_per_source_rank: input.tokens_per_source_rank.clone(),
        back_pass: None,
    }
}

/// The design's kernels where the worklets take a choice (module doc).
pub const DESIGN_KERNELS: Glm53FlashDflash2Kernels = Glm53FlashDflash2Kernels {
    router_gate: &["vllm_gate_linear"],
    // Prefill-only roles run the PD prefill head's kernels (SSEngine's).
    kda_chunk_prefill: SSENGINE_PREFILL_KERNELS.kda_chunk_prefill,
    kda_conv_prefill: SSENGINE_PREFILL_KERNELS.kda_conv_prefill,
    kda_in_out_proj: &["flashinfer_cutedsl_bf16", "torch_linear_vllm"],
    kda_conv_verify: &["cuda_persistent_wy_mma"],
    // The 3xTF32 tensor-core fold (checked against the fork's commit before
    // timing) is faster from a mean commit length of about 4.
    kda_commit: &["cuda_persistent_ws", "cuda_persistent_ws_tf32_mma"],
    // FlashInfer's TRT-LLM routed kernel is faster at a few dozen tokens and
    // below (the vLLM fork's choice on this layout).
    routed_moe: &[
        "cutedsl_routed_fused_fc1_fc2_sm100",
        "flashinfer_trtllm_routed_sm100",
    ],
    // DeepSelect wins past 32K contexts, vLLM's persistent top-k below.
    dsa_topk_decode: &["deep_select", "vllm_cuda"],
    dsa_topk_prefill: SSENGINE_PREFILL_KERNELS.dsa_topk_prefill,
    // Each boundary prices at the fastest measured row of the TileLang
    // kernel, the one-launch CUDA kernel and DeepGEMM's mega mHC kernel
    // (SSEngine's prefill boundary) at its rows per rank.
    mhc_post_pre: &[
        "vllm_tilelang",
        "cuda_one_launch",
        "deepgemm_mega_nonshifted",
    ],
    mhc_sum_post_pre: &["vllm_tilelang_post_addend", "cuda_one_launch"],
    // The fork's eager torch glue, as the vLLM tag.
    dsa_fork_glue: &["torch_vllm"],
    // The fused routed MoE behind the triggered fixed-pattern exchange with a
    // PDL router, shared-expert GEMMs capped at 64 SMs: capped + triggered
    // block with the shared expert (Slurm 21728) minus the uncapped,
    // untriggered block without it (21710), 4.52 / 6.54 / 5.26 / 6.12 us at
    // 8 / 32 / 128 / 256 rows per rank. Fitted in
    // `model/fit_glm53_flash_moe_shared_overlap.py` to the leaves' routed chain
    // and (uncapped) shared expert; residual -0.7 / -1.6 / +0.4 / +1.2 us.
    moe_shared_overlap: 0.9557,
};

/// Verify windows (`1 + draft_tokens`) the vendored `cuda_persistent_wy_mma`
/// conv + verify is compiled for (`-DSQ`, a compile-time parameter).
pub const WY_MMA_CONV_VERIFY_WINDOWS: [u32; 2] = [4, 8];

/// [`DESIGN_KERNELS`] at draft depth `draft_tokens`: at a verify window the
/// vendored conv + verify has no build for, the fork's CuTe RecoverSSM verify
/// (the only other kernel for the default conv pages).
pub fn design_kernels(draft_tokens: u32) -> Glm53FlashDflash2Kernels {
    let kda_conv_verify = if WY_MMA_CONV_VERIFY_WINDOWS.contains(&(draft_tokens + 1)) {
        DESIGN_KERNELS.kda_conv_verify
    } else {
        crate::unison::model::glm53_flash_config::RECOVERSSM_CUTE_BACKENDS
    };
    Glm53FlashDflash2Kernels {
        kda_conv_verify,
        ..DESIGN_KERNELS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::contract::{SpeculativeArchGroupInput, SpeculativeDecodeInput};

    #[test]
    fn each_verify_request_reaches_the_target_once_at_its_final_context() {
        // Two decodes at width 4 beside one prefill chunk: the target sees two
        // decode requests at their final KV lengths, and eight decode tokens.
        let input = SpeculativeArchInput {
            draft_tokens: 3,
            groups: vec![SpeculativeArchGroupInput {
                batch_tokens: 16 + 8,
                prefill_tokens: 16,
                decode_tokens: 8,
                prefill_chunk_pairs: vec![(100, 16)],
                decode_requests: vec![
                    SpeculativeDecodeInput {
                        kv_len: 10,
                        query_len: 4,
                        committed_rows: 2,
                    },
                    SpeculativeDecodeInput {
                        kv_len: 50,
                        query_len: 4,
                        committed_rows: 4,
                    },
                ],
                total_kv_len: 6 + 46,
            }],
            tokens_per_source_rank: vec![24],
            dsa_cp: Vec::new(),
        };
        let target = verify_batch(&input);
        let group = &target.groups[0];
        assert_eq!(group.decode_kv_lens, vec![10, 50]);
        assert_eq!(group.decode_tokens, 8);
        assert_eq!(group.prefill_tokens, 16);
        assert_eq!(group.batch_tokens, 24);
        assert_eq!(group.prefill_chunk_pairs, vec![(100, 16)]);
        assert_eq!(group.total_kv_len, 52);
        assert_eq!(target.tokens_per_source_rank, vec![24]);
    }

    /// Catches a draft depth priced on the vendored conv + verify at a
    /// window it has no build for.
    #[test]
    fn depths_without_a_wy_mma_build_verify_on_the_fork_kernel() {
        for k in 1..=7 {
            let kernels = design_kernels(k);
            let expected = if k == 3 || k == 7 {
                DESIGN_KERNELS.kda_conv_verify
            } else {
                crate::unison::model::glm53_flash_config::RECOVERSSM_CUTE_BACKENDS
            };
            assert_eq!(kernels.kda_conv_verify, expected, "k {k}");
            assert_eq!(
                Glm53FlashDflash2Kernels {
                    kda_conv_verify: DESIGN_KERNELS.kda_conv_verify,
                    ..kernels
                },
                DESIGN_KERNELS,
                "k {k}"
            );
        }
    }
}
