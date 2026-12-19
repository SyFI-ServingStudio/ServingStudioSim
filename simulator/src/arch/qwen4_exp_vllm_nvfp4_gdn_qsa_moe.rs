//! Qwen4Exp hybrid decoders (`Qwen4ExpForConditionalGeneration`, text only)
//! with ModelOpt mixed-precision weights on one GPU under the vLLM fork,
//! drafting with the checkpoint's native MTP layer. Measured against the
//! diverse_100 capture of `nvidia/Qwen3.8-Flash-Next-NVFP4` at TP1 on B200
//! (Model Runner V2, breakable CUDA graphs, FULL_AND_PIECEWISE, MTP k = 3).
//!
//! ```text
//! prologue     embed, hidden.repeat (hc_count streams)
//! per layer    [PLE] attn HC mix, GDN or QSA, mlp HC mix, MoE block
//!                                                   (Scale per layer group)
//! epilogue     final HC mixer, MTP hidden-buffer copy, target head (logits
//!              rows), rejection-sampling placeholders
//! draft        MTP step 0 over every target row: FC prelude, attn HC mix,
//!              QSA, mlp HC mix, FP8-block MoE block, final mixer, greedy head
//!              on the request endpoints; then one endpoint pass folded
//!              `draft_tokens - 1` times
//! prep         engine preprocess placeholders
//! ```
//!
//! Every linear outside the experts is BF16 `F.linear`; there is no Inductor,
//! so every norm is the hyper-connection module's own entry norm
//! (`hc_combine_norm`, or `grouped_rms_norm` where no combine is pending: layer
//! 0 and the module right after a PLE block, whose `hc_combine` runs inside the
//! PLE worklet). The final mixer is the last norm. At decode widths a block
//! module's down GEMM, SiLU, up GEMM and gate mix collapse into the two fused
//! CuTe-DSL launches `hc_down_silu` and `hc_up_gate_mix` (3 launches per module).
//!
//! A step of at most the largest capture size replays a CUDA graph: the graph
//! pieces run on the token count padded to the next captured size. A uniform
//! verify step (no prefill, no clipped verify) replays a FULL graph, so
//! `_run_qsa`, the n-gram ids, the PLE lookup and its finalize copy run at the
//! padded rows; the GDN verify kernels and the PLE short conv skip padded
//! requests, so they cost only the real ones. A step with a prefill runs the
//! eager breaks over the real rows. Larger steps run eagerly. The draft
//! recurrent pass replays the drafter's FULL graph at the padded request count.
//!
//! Not modeled: the post-step bookkeeping launches (`_post_update_kernel`,
//! `postprocess_mamba_fused_kernel`) and host overhead.

use anyhow::Result;

use crate::arch::contract::{SpeculativeArchInput, SpeculativeUnifiedModel};
use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::graph_padded_tokens;
use crate::arch::kv_layout::{
    gqa_kv_bytes_per_token, hybrid_attention_block_tokens, EngineOverhead, KvCacheLayout,
    KvCachePart,
};
pub use crate::arch::qwen4_exp_model_cfg::{
    PleTableResidency, Qwen4ExpCacheDtype, Qwen4ExpExecutionMode,
};
use crate::arch::qwen4_exp_model_cfg::{Qwen4ExpMixer, Qwen4ExpModelCfg, Qwen4ExpMtpExperts};
use crate::op::attention::ring_tokens;
use crate::op::Op;
use crate::timing::bridge::DType;
use crate::timing::expert_demand::ExpertDemand;
use crate::timing::kernels::{
    ElementwiseKernel, ElementwiseKernelConfig, ElementwiseKernelInput, EmbeddingRowGatherKernel,
    EmbeddingRowGatherKernelConfig, EmbeddingRowGatherKernelInput,
};
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode, GraphOverlap,
    LeafMetrics, PerfApiBridge, SlotInput,
};
use crate::worklet::bf16_gated_shared_expert_local::Bf16GatedSharedExpertLocalWorkletConfig;
use crate::worklet::engine_prep_local::{
    EagerLaunches, EnginePrepLocalWorklet, EnginePrepLocalWorkletConfig,
    EnginePrepLocalWorkletInput, EnginePrepLocalWorkletResolved, UnitBytes,
};
use crate::worklet::glm53_common::{atomic, elementwise, push_or_zero, Glm53WeightPrecision};
use crate::worklet::glm53_moe_local::Glm53RoutedMoeLocalWorkletConfig;
use crate::worklet::hc_mix_local::{
    HcMixEntry, HcMixLocalWorklet, HcMixLocalWorkletConfig, HcMixLocalWorkletInput,
    HcMixLocalWorkletResolved,
};
use crate::worklet::mtp_fc_prelude_local::{
    MtpFcPreludeLocalWorklet, MtpFcPreludeLocalWorkletConfig, MtpFcPreludeLocalWorkletInput,
    MtpFcPreludeLocalWorkletResolved,
};
use crate::worklet::nvfp4_moe_local::Nvfp4MoeLocalWorkletConfig;
use crate::worklet::ple_local::{
    PleLocalWorklet, PleLocalWorkletConfig, PleLocalWorkletInput, PleLocalWorkletResolved,
};
use crate::worklet::spec_head_local::{
    SpecHeadLocalWorklet, SpecHeadLocalWorkletConfig, SpecHeadLocalWorkletInput,
    SpecHeadLocalWorkletResolved,
};
use crate::worklet::spec_sample_local::{
    SpecSampleLocalWorklet, SpecSampleLocalWorkletConfig, SpecSampleLocalWorkletInput,
    SpecSampleLocalWorkletResolved,
};
use crate::worklet::vllm_bf16_gdn_spec_local::{
    VllmBf16GdnSpecLocalWorklet, VllmBf16GdnSpecLocalWorkletConfig,
    VllmBf16GdnSpecLocalWorkletInput, VllmBf16GdnSpecLocalWorkletResolved,
};
use crate::worklet::bf16_moe_local::Bf16MoeLocalWorkletConfig;
use crate::worklet::vllm_bf16_moe_shared_stream_local::{
    VllmBf16MoeSharedStreamLocalWorklet, VllmBf16MoeSharedStreamLocalWorkletConfig,
    VllmBf16MoeSharedStreamLocalWorkletResolved,
};
use crate::worklet::vllm_fp8_moe_shared_stream_local::{
    VllmFp8MoeSharedStreamLocalWorklet, VllmFp8MoeSharedStreamLocalWorkletConfig,
    VllmFp8MoeSharedStreamLocalWorkletInput, VllmFp8MoeSharedStreamLocalWorkletResolved,
};
use crate::worklet::vllm_nvfp4_moe_shared_stream_local::{
    RouterInGraphPenalty, VllmNvfp4MoeSharedStreamLocalWorklet,
    VllmNvfp4MoeSharedStreamLocalWorkletConfig,
    VllmNvfp4MoeSharedStreamLocalWorkletInput, VllmNvfp4MoeSharedStreamLocalWorkletResolved,
};
use crate::worklet::vllm_qsa_attn_local::{
    VllmQsaAttnLocalWorklet, VllmQsaAttnLocalWorkletConfig, VllmQsaAttnLocalWorkletInput,
    VllmQsaAttnLocalWorkletResolved,
};

const ARCH_KIND: &str = "qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative";
const ACTIVATION_DTYPE: DType = DType::Bf16;
/// The attention kernel block the hybrid block is a multiple of
/// (`MultipleOf(16)`, `qsa.py:434-442`).
/// Eager launches per speculative step beyond the leaves `prep` and `sample` price.
const EAGER_STEP_LAUNCHES: u32 = 52;

/// Sampler and input-prep GPU time that grows with the batch beyond what the
/// leaves price, in us per request past the first.
///
/// T3 (nsys, 1x B200, `qwen4_35b_nsys_concurrency.md`) measures the eager
/// sampler/prep launches at 192 / 231 / 369 / 1012 us per decode step at
/// 1 / 8 / 32 / 128 requests. The `sample` and `prep` leaves grow by only
/// 6 / 20 / 84 us over the same range; the residual is 33 / 157 / 736 us, a
/// straight line of 4.7-5.8 us per request. The write-up names no kernel for
/// it, so this is a fitted term (least squares through the origin on the three
/// residuals), zero at one request so the c1 step is unchanged.
const SAMPLER_PREP_FIT_US_PER_EXTRA_REQUEST: f32 = 5.75;

/// Same-stream PDL overlap inside the replayed FULL graphs. The nsys traces
/// at c1/c8/c32/c128 show 836/1129/864/1134 us of it per step, nearly
/// independent of M (it counts launches, not bytes), over about 1000 graph
/// kernels: about 1 us each. Leaves are profiled in isolation, so each
/// graph leaf gives back this much per kernel it launches (the fused MoE
/// leaf runs four: routing, FC1, FC2, finalize), capped at a share of its own
/// time. T3 measures the in-graph MoE chain 6.2 / 3.3 / 4.6 / 5.3 us per layer
/// below its isolated kernel sum at M = 4 / 32 / 128 / 512.
const GRAPH_PDL_CREDIT_US: f32 = 0.7;
const GRAPH_PDL_MAX_SHARE: f32 = 0.35;

/// In-graph excess of the router GEMM at 17-64 rows, per launch, in us.
///
/// The router is plain BF16 `F.linear` (N = 256, K = 2048, no fp32 out); from
/// 17 rows cuBLAS runs it as an `nvjet_sm100_tst_*_splitK` kernel plus a
/// `splitKreduce`. T3 traces (`t3_work/c8,c32,c128` (M = 32, 128, 512), `rep64` and
/// `c256/chat_c16_off,chat_c64_off`, router = the GEMM on the routing stream
/// right before `cvt_fp16_to_fp4` and `routingIndices*`, reduce grid
/// (8, M/16) = N 256 x M) put the pair's in-graph interval union at
/// 8.90 us at M = 32 (32x64_4x1_v splitK, 16 CTAs, 62730 layers) and
/// 9.06 us at M = 64 (64x32_2x2 splitK, 16 CTAs, 46289 layers), against
/// 6.34 / 6.63 us for the isolated `torch_linear_vllm` rows: the splitK kernel
/// runs 3.7-6.7 us instead of 4.5 and the reduce starts after a gap. The leaf
/// is charged 5.51 / 5.86 us there (the row less the 0.7 us PDL credit), so it
/// is 3.39 / 3.20 us short of the trace; 3.3 is their mean.
///
/// Not extended past 64 rows: at M = 128 (64x32_2x4 splitK, 32 CTAs) the pair
/// is 5.76 us in graph against 6.52 isolated, already priced; at M = 512 the
/// router is a single non-splitK nvjet (5.92 us in graph, 5.54 isolated).
const ROUTER_SPLITK_IN_GRAPH_PENALTY_US: f32 = 3.3;
const ROUTER_SPLITK_MIN_ROWS: u32 = 17;
const ROUTER_SPLITK_MAX_ROWS: u32 = 64;

/// `execution_mode: eager` default host cost per launch, in us: the mixed-step
/// host floor's non-QSA part ([`MIXED_STEP_HOST_OTHER_MS`], 17.0 ms) over the
/// ~835 eager GDN/QSA launches T1 counts in such a step.
pub const DEFAULT_EAGER_HOST_US_PER_LAUNCH: f32 = 20.4;
/// `execution_mode: megakernel` default credit per launch boundary, in us: the
/// top of the 0.5-1.3 us per-kernel PDL overlap T3 measured. An assumption.
pub const DEFAULT_MEGAKERNEL_CREDIT_US_PER_LAUNCH: f32 = 1.3;

/// What-if knobs that change a step's host side, launch credit or drafter,
/// never a kernel row. The default is the calibrated vLLM baseline.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ExpWhatIf {
    pub execution_mode: Qwen4ExpExecutionMode,
    pub eager_host_us_per_launch: f32,
    pub megakernel_credit_us_per_launch: f32,
    /// `(requests, us)` drafter cost replacing the MTP stage; empty keeps MTP.
    pub draft_stage_us: Vec<(f32, f32)>,
    /// Table drafter's extra us per scheduled target row.
    pub draft_stage_us_per_target_token: f32,
}

impl Default for Qwen4ExpWhatIf {
    fn default() -> Self {
        Self {
            execution_mode: Qwen4ExpExecutionMode::Vllm,
            eager_host_us_per_launch: DEFAULT_EAGER_HOST_US_PER_LAUNCH,
            megakernel_credit_us_per_launch: DEFAULT_MEGAKERNEL_CREDIT_US_PER_LAUNCH,
            draft_stage_us: Vec::new(),
            draft_stage_us_per_target_token: 0.0,
        }
    }
}

impl Qwen4ExpWhatIf {
    /// Validate a drafter table: at least two points, requests strictly
    /// increasing from at least one, costs non-negative.
    pub fn check(&self) -> std::result::Result<(), String> {
        let t = &self.draft_stage_us;
        if t.len() == 1 {
            return Err("draft_stage_us needs at least two [requests, us] points".into());
        }
        if t.iter().any(|&(r, us)| r < 1.0 || us < 0.0) {
            return Err("draft_stage_us: requests must be >= 1 and us >= 0".into());
        }
        if t.windows(2).any(|w| w[1].0 <= w[0].0) {
            return Err("draft_stage_us: requests must be strictly increasing".into());
        }
        if !(self.eager_host_us_per_launch >= 0.0
            && self.megakernel_credit_us_per_launch >= 0.0
            && self.draft_stage_us_per_target_token >= 0.0)
        {
            return Err("eager/megakernel per-launch terms must be >= 0".into());
        }
        Ok(())
    }

    /// The in-graph credit every section takes instead of the calibrated one,
    /// or `None` to keep it.
    fn overlap_override(&self) -> Option<Option<GraphOverlap>> {
        match self.execution_mode {
            Qwen4ExpExecutionMode::Vllm | Qwen4ExpExecutionMode::FullGraph => None,
            Qwen4ExpExecutionMode::Eager => Some(None),
            Qwen4ExpExecutionMode::Megakernel => Some(Some(GraphOverlap {
                credit_ms: self.megakernel_credit_us_per_launch * 1e-3,
                max_share: GRAPH_PDL_MAX_SHARE,
            })),
        }
    }

    /// Wall time of a step from its GPU time and its launch count.
    fn step_time_ms(
        &self,
        gpu_ms: f32,
        host_floor_ms: f32,
        launches: u32,
        batch: &NormalizedBatch,
    ) -> f32 {
        match self.execution_mode {
            Qwen4ExpExecutionMode::Vllm => step_time_ms(gpu_ms, host_floor_ms, batch),
            Qwen4ExpExecutionMode::FullGraph => step_time_ms(gpu_ms, 0.0, batch),
            Qwen4ExpExecutionMode::Megakernel => gpu_ms,
            Qwen4ExpExecutionMode::Eager => {
                gpu_ms.max(launches as f32 * self.eager_host_us_per_launch / 1000.0)
            }
        }
    }
}

fn graph_overlap() -> Option<GraphOverlap> {
    Some(GraphOverlap {
        credit_ms: GRAPH_PDL_CREDIT_US * 1e-3,
        max_share: GRAPH_PDL_MAX_SHARE,
    })
}

/// Host floor of a step that carries prefill rows and decode rows, in ms.
///
/// Such a step is not a FULL graph: it replays PIECEWISE graphs and runs the 30
/// GDN layers and 11 QSA invocations (10 target + MTP step 0) eagerly, about
/// 835 launches (T1, `qwen4_35b_prefill_nsys.md`), so the device waits for the
/// host. T1 (nsys, c4 / c16) measured the period flat at 35.3 ms + 0.44 us per
/// prefill token under the profiler, which inflates host time about 1.4x (T5);
/// that gave a 25.2 ms base. T8 (unprofiled, `--enable-logging-iteration-details`,
/// `lor-b200-handoff/results/T8`) shows the floor lower: ctx8k steps with a
/// 128-token chunk (the GPU time is 11-12 ms, so the step is host-bound) and 1-20
/// decode rows take 21.0 ms (ReplaySSM off 20.5 / 21.8 / 21.2 ms at 1-3 / 4-8 /
/// 9-20 decodes, on 22.4 / 20.1 / 24.9; 118 steps), and with 41-70 decodes and
/// at most 700 prefill tokens 17.4-20.1 ms (68 steps): no growth with the decode
/// count. So the base is 21.0 ms at that chunk, [`MIXED_STEP_HOST_OTHER_MS`] +
/// 11 x [`QSA_PLAN_HOST_MS`] (T5, unprofiled) + the prefill slope, and the T1
/// per-decode-token slope is gone.
///
/// A step with prefill rows and no decode rows (a lone request's prompt chunks,
/// c1) has no floor: T8 logs 9.1 ms for a 128-token chunk (ReplaySSM off; 8.3 on)
/// and 21.5 / 23.2 ms for 1664 / 2048 tokens, the GPU time to within 2 ms.
const MIXED_STEP_HOST_OTHER_MS: f32 = 17.0;
const QSA_PREFILL_INVOCATIONS: f32 = 11.0;
const MIXED_STEP_HOST_US_PER_PREFILL_TOKEN: f32 = 0.31;
/// FlashInfer `plan()` host time per QSA prefill invocation, unprofiled (T5).
const QSA_PLAN_HOST_MS: f32 = 0.36;

/// ReplaySSM (`--use-replayssm`) is priced from same-VM nsys off/on pairs at
/// 16 / 64 / 128 / 256 chat requests (`replayssm_rows_c256/summary.md`, Tables
/// 1-5) and the T2 pair at one request (`t2_replayssm_gaps/summary.md`).
/// Every table is `(requests R, microseconds)`, piecewise linear in R and
/// extended past its ends along the end segment. R is the step's spec-verify
/// requests (M = 4R rows at k = 3).
///
/// Decode-only step, per GDN layer: the replay verify + `direct_copy` +
/// `layer_norm_fwd` minus the fused `gdn_decode_post_conv_mtp` they replace.
/// Verify is concave in R (about 20 us + 0.98 us per request) while the off
/// kernel is 7 + 1.68 R, so the saving steepens past c64: R = 16..256 measure
/// +0.1 / -18.9 / -64.9 / -150.0 us. The profiled off rows price the off kernel
/// within 2% of the trace (35.6 / 113.5 / 218.8 / 432.3 against 35.1 / 113.6 /
/// 223.4 / 437.8 us at 16 / 64 / 128 / 256), so the delta rides on them.
const REPLAY_DECODE_LAYER_DELTA_US: [(f32, f32); 5] = [
    (1.0, 1.5),
    (16.0, 0.1),
    (64.0, -18.9),
    (128.0, -64.9),
    (256.0, -150.0),
];
/// Per GDN layer, the replay core itself: verify + `direct_copy` +
/// `layer_norm_fwd`, 10.0 at one request (T2: 5.6 + 2.7 + 1.7), then
/// 30.2 + 3.0 + 2.1, 88.0 + 4.1 + 2.6, 147.8 + 6.7 + 3.9, 247.3 + 10.6 + 6.7
/// at R = 16 / 64 / 128 / 233 and 269.2 + 11.8 + 7.1 at 256.
const REPLAY_LAYER_CORE_US: [(f32, f32); 6] = [
    (1.0, 10.0),
    (16.0, 35.3),
    (64.0, 94.7),
    (128.0, 158.4),
    (233.0, 264.6),
    (256.0, 288.1),
];
/// Per GDN layer, what the sim prices the off server's GDN spec core at in a
/// step that also carries prefill rows: the Triton
/// `fused_sigmoid_gating_delta_rule_update` (`gdn_recurrent_decode`,
/// `vllm_triton_sigmoid_gating` rows; the trace has 291 us per layer at 127
/// requests, Table 5). A mixed step does not use the fused decode kernel, so
/// ReplaySSM saves its cost minus [`REPLAY_LAYER_CORE_US`]. Read off the model's
/// own leaf at R = 1 / 16 / 49 / 64 / 128 / 176 / 256 with a 140-token chunk.
const MIXED_OFF_CORE_US: [(f32, f32); 7] = [
    (1.0, 9.6),
    (16.0, 39.3),
    (49.0, 111.8),
    (64.0, 144.0),
    (128.0, 281.3),
    (176.0, 384.0),
    (256.0, 555.0),
];
/// ReplaySSM per step, microseconds: materialize (8.1 per request), postprocess,
/// compact and reset launches plus the extra mamba state copies (1.9-2.0 per
/// request). Linear in R: 174 / 659 / 1307 / 2583 measured at R = 16 / 64 / 128
/// / 256, 23 at one request. The ctx8k mixed steps agree (materialize 1059 and
/// state copies +239 us at 127 requests).
const REPLAY_STEP_EXTRA_US: [(f32, f32); 5] = [
    (1.0, 23.0),
    (16.0, 174.0),
    (64.0, 659.0),
    (128.0, 1307.0),
    (256.0, 2583.0),
];

/// Piecewise-linear `table(x)`, extended along the first or last segment.
fn interp_us(table: &[(f32, f32)], x: f32) -> f32 {
    let i = table.partition_point(|&(r, _)| r <= x).clamp(1, table.len() - 1);
    let ((x0, y0), (x1, y1)) = (table[i - 1], table[i]);
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

/// GPU ms ReplaySSM adds to a step of `requests` spec-verify requests over
/// `gdn_layers` GDN layers. `mixed` is a step that also carries prefill rows,
/// where the off server's spec core is the Triton sigmoid-gating kernel and the
/// per-layer saving is its cost minus the replay core.
fn replayssm_step_ms(requests: u32, gdn_layers: u32, mixed: bool) -> f32 {
    if requests == 0 {
        return 0.0;
    }
    let r = requests as f32;
    let layer = if mixed {
        interp_us(&REPLAY_LAYER_CORE_US, r) - interp_us(&MIXED_OFF_CORE_US, r)
    } else {
        interp_us(&REPLAY_DECODE_LAYER_DELTA_US, r)
    };
    ((gdn_layers as f32) * layer + interp_us(&REPLAY_STEP_EXTRA_US, r)) / 1000.0
}

/// Idle time between two decode-only FULL-graph steps, `(requests, us)`: the
/// step's wall time minus its GPU-busy union. T3 (`qwen4_35b_T3_digest.md`)
/// measures 138 / 158 / 174 us (median) at 8 / 32 / 128 requests (M = 32 / 128
/// / 512 rows). At one request the unprofiled ITL (2.63 ms x 1.44 accepted =
/// 3.79 ms) sits about 70 us over the 3718 us busy union
/// (`qwen4_35b_c1_nsys_vs_sim.md`); the nsys-only 1.7 ms gap there is a
/// profiler artifact and is not modeled. The step's own kernels are priced
/// from profiled rows, which carry no inter-step idle, so a decode-only step
/// gets this on top. Past 128 requests the gap is held flat.
const DECODE_STEP_GAP_US: [(f32, f32); 4] =
    [(1.0, 70.0), (8.0, 138.0), (32.0, 158.0), (128.0, 174.0)];

/// Host gap after a decode-only step, in ms (zero for a step with prefill
/// rows: its host floor already covers the host side).
fn decode_step_gap_ms(batch: &NormalizedBatch) -> f32 {
    if batch.target.prefill_tokens() > 0 {
        return 0.0;
    }
    let r = (batch.request_count as f32).clamp(1.0, 128.0);
    interp_us(&DECODE_STEP_GAP_US, r) / 1000.0
}

/// Wall time of a step from its GPU time: a prefill-bearing step is the longer
/// of its host floor and its GPU time; a decode-only step is its GPU time plus
/// the inter-step gap.
///
/// A prefill-bearing step carries no host time past its GPU time. T8 (the
/// hit-free ctx8k sweep with `--enable-logging-iteration-details`,
/// `lor-b200-handoff/results/T8`) logs 36.2 ms per step at the ~130-decode,
/// ~1.5k-prefill-token plateau with ReplaySSM off and 33.3 ms on, and the
/// engine's wall per step equals that iteration time to 0.1 ms. The sim's GPU
/// time alone is 37.6 / 35.3 ms there, above it, so nothing is left to add. The
/// earlier 3 ms (commit 1b7ac47e) was calibrated on a 42.2 ms plateau whose
/// requests partly hit the prefix cache.
fn step_time_ms(gpu_ms: f32, host_floor_ms: f32, batch: &NormalizedBatch) -> f32 {
    if batch.target.prefill_tokens() > 0 {
        gpu_ms.max(host_floor_ms)
    } else {
        gpu_ms.max(host_floor_ms) + decode_step_gap_ms(batch)
    }
}

/// `(extra sampler/prep GPU ms, host floor ms)` of a step.
fn step_host_terms(batch: &NormalizedBatch) -> (f32, f32) {
    let extra_sampler_ms = SAMPLER_PREP_FIT_US_PER_EXTRA_REQUEST
        * batch.request_count.saturating_sub(1) as f32
        / 1000.0;
    let prefill = batch.target.prefill_tokens();
    let host_floor_ms = if prefill == 0 || batch.target.tokens() == prefill {
        0.0
    } else {
        MIXED_STEP_HOST_OTHER_MS
            + QSA_PREFILL_INVOCATIONS * QSA_PLAN_HOST_MS
            + MIXED_STEP_HOST_US_PER_PREFILL_TOKEN * prefill as f32 / 1000.0
    };
    (extra_sampler_ms, host_floor_ms)
}
/// `_align_hybrid_block_size`'s alignment: with prefix caching it is
/// lcm(backend kernel block 16, the FlashInfer GDN prefill's checkpoint
/// alignment 64 -- `gdn_attn.py` `FLASHINFER_GDN_CHECKPOINT_ALIGNMENT`). The
/// logged blocks 2176 / 2688 (35B, off / ReplaySSM) are 34 / 42 x 64; an
/// alignment of 16 gave 2144 / 2640.
const KERNEL_BLOCK_TOKENS: u64 = 64;
/// Upstream main's per-mamba-group prefill-checkpoint block under prefix
/// caching (`abstract.py` `num_prefill_checkpoint_blocks`, #61452 era).
const PREFILL_CHECKPOINT_BLOCKS: u32 = 1;
/// `VocabParallelEmbedding` keeps the vocabulary in HBM.
const DEVICE: &str = "device";

/// BF16 `F.linear` in the serving fork's torch.
const GEMM_BACKENDS: &[&str] = &["torch_linear_vllm"];
/// BF16 linears that vLLM routes through `cuda_skinny_unquantized_gemm`: the CuTe-DSL
/// skinny GEMM at the exact token counts its `(n, k)` plan lists, `F.linear` at any
/// other count. Only layers built with `maybe_use_skinny_gemm` use it (GDN projections,
/// QSA qkv/o, the router, the shared expert, the LM heads); the HC and PLE
/// projections stay on `GEMM_BACKENDS`.
const SKINNY_GEMM_BACKENDS: &[&str] = &["vllm_skinny_linear"];
/// The fork's Triton kernels (HC, PLE, QSA, GDN conv / post-conv / norm).
const VLLM_TRITON_BACKENDS: &[&str] = &["vllm_triton"];
/// `GatedResidual`'s fused launches on SM100 (`hc_down_silu`, `hc_up_gate_mix`):
/// CuTe-DSL at small M, tcgen05 from the shape's crossover.
const HC_FUSED_BACKENDS: &[&str] = &["vllm_gated_residual"];
/// Eager torch launches, measured in the serving fork's venv.
const TORCH_BACKENDS: &[&str] = &["torch_vllm"];
/// `F.embedding` row gather of a device-resident PLE table.
const DEVICE_GATHER_BACKENDS: &[&str] = &["torch"];
const STRIDED_COPY_BACKENDS: &[&str] = &["torch_strided_copy_vllm"];
const CAT_BACKENDS: &[&str] = &["torch_cat_vllm"];
/// `index_select` / `index_copy_` / state gather-scatter: eager torch too.
const INDEXED_ROW_COPY_BACKENDS: &[&str] = TORCH_BACKENDS;
/// Triton launches priced as byte placeholders (sampler, engine prep).
const TRITON_ELEMENTWISE_BACKENDS: &[&str] = &["triton"];
/// `F.embedding` over the BF16 vocabulary.
const EMBEDDING_BACKENDS: &[&str] = &["torch"];
const GEMMA_NORM_BACKENDS: &[&str] = &["vllm_gemma_native"];
const CHUNK_DELTA_RULE_BACKENDS: &[&str] = &["flashinfer"];
const SIGMOID_GATING_DECODE_BACKENDS: &[&str] = &["vllm_triton_sigmoid_gating"];
/// `fused_gdn_decode_post_conv_mtp`.
const FUSED_VERIFY_BACKENDS: &[&str] = &["vllm_cuda"];
/// FlashInfer `gvr_2` top-k (`ops/qsa_indexer.py` on SM100, `top_k` 512, 1024
/// or 2048): the decode call over the padded decode row, the prefill call over
/// the batch's longest row rounded to 64. No cooperative kernel runs.
const TOPK_BACKENDS: &[&str] = &["flashinfer_gvr2"];
const PREFILL_TOPK_BACKENDS: &[&str] = &["flashinfer_gvr2_prefill"];
/// FlashInfer's token-sparse paged prefill (`ops/qsa_flashinfer.py`).
const FLASHINFER_QSA_PREFILL_BACKENDS: &[&str] = &["flashinfer_ts"];
/// `qsa_flashinfer.GROUP_SIZE`: query rows FlashInfer packs per selection group.
const FLASHINFER_QSA_GROUP_SIZE: u32 = 8;
const QUANT_BACKENDS: &[&str] = &["vllm_cuda"];
/// `SiluAndMul.forward_cuda` (`torch.ops._C.silu_and_mul`).
const SILU_AND_MUL_BACKENDS: &[&str] = &["vllm_cuda"];
const NVFP4_MOE_BACKENDS: &[&str] = &["flashinfer_trtllm_sm100"];
const FP8_BLOCK_MOE_BACKENDS: &[&str] = &["flashinfer_trtllm_fp8_block_sm100"];
/// `trtllm_bf16_moe`: vLLM's unquantized MoE oracle tries FlashInfer TRT-LLM
/// first on SM100.
const BF16_MOE_BACKENDS: &[&str] = &["flashinfer_trtllm_sm100"];
/// The body experts' NVFP4 scale group.
const NVFP4_GROUP_SIZE: u32 = 16;
/// `RoutingMethodType.Renormalize` with `norm_topk_prob`.
const ROUTING_METHOD: &str = "renormalize_naive";
const INT32_BYTES: u32 = 4;
const INT64_BYTES: u32 = 8;

/// Deployment layout: one GPU, MTP drafting.
#[derive(Clone, Debug)]
pub struct Qwen4ExpVllmParallel {
    pub max_model_len: u32,
    pub gpu_name: String,
    /// vLLM `--cudagraph-capture-sizes`; empty runs eager (no padding).
    pub cudagraph_capture_sizes: Vec<u32>,
    /// MTP `num_speculative_tokens`.
    pub draft_tokens: u32,
    pub kv_cache_dtype: Qwen4ExpCacheDtype,
    pub indexer_kv_dtype: Qwen4ExpCacheDtype,
    pub ple_table_residency: PleTableResidency,
    /// `Some(B)` under vLLM `--use-replayssm` with `replayssm_buffer_len` B.
    pub replayssm_buffer_len: Option<u32>,
    /// Execution-mode and drafter what-ifs; the default is the baseline.
    pub what_if: Qwen4ExpWhatIf,
}

/// A run of layers with one identical shape, folded by `Scale{n}`.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ExpLayerGroup {
    pub label: String,
    pub layers: Vec<u32>,
    mixer: Qwen4ExpMixer,
    /// `GroupedNorm` where no combine is pending: layer 0 and a PLE layer.
    attn_entry: HcMixEntry,
    ple: PleSlot,
}

/// Whether a layer starts with a PLE block, and whether a hyper-connection
/// combine is pending when it does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleSlot {
    None,
    /// PLE in layer 0: no combine is pending.
    First,
    /// PLE after layer 0: the pending combine runs standalone first.
    AfterCombine,
}

pub fn layer_groups(model: &Qwen4ExpModelCfg) -> Vec<Qwen4ExpLayerGroup> {
    let mut groups: Vec<Qwen4ExpLayerGroup> = Vec::new();
    for (layer, &mixer) in model.mixers.iter().enumerate() {
        let layer = layer as u32;
        let ple = match (model.ple_layers.contains(&layer), layer) {
            (false, _) => PleSlot::None,
            (true, 0) => PleSlot::First,
            (true, _) => PleSlot::AfterCombine,
        };
        let attn_entry = if layer == 0 || ple != PleSlot::None {
            HcMixEntry::GroupedNorm
        } else {
            HcMixEntry::CombineNorm
        };
        if let Some(group) = groups
            .iter_mut()
            .find(|g| g.mixer == mixer && g.attn_entry == attn_entry && g.ple == ple)
        {
            group.layers.push(layer);
            continue;
        }
        let kind = match mixer {
            Qwen4ExpMixer::Gdn => "gdn",
            Qwen4ExpMixer::Qsa => "qsa",
        };
        let label = match (layer, ple) {
            (_, PleSlot::First | PleSlot::AfterCombine) => format!("{kind}_ple"),
            (0, PleSlot::None) => format!("{kind}_first"),
            _ => kind.to_string(),
        };
        groups.push(Qwen4ExpLayerGroup {
            label,
            layers: vec![layer],
            mixer,
            attn_entry,
            ple,
        });
    }
    groups
}

/// Every configuration the model is built from.
#[derive(Clone, Debug)]
pub struct Qwen4ExpVllmConfigs {
    pub model: Qwen4ExpModelCfg,
    pub parallel: Qwen4ExpVllmParallel,
    pub groups: Vec<Qwen4ExpLayerGroup>,
    pub kv_cache_layout: KvCacheLayout,
    pub embedding: EmbeddingRowGatherKernelConfig,
    /// `hidden.repeat(1, hc_count)`.
    pub hidden_repeat: ElementwiseKernelConfig,
    pub hc_grouped: HcMixLocalWorkletConfig,
    pub hc_combine: HcMixLocalWorkletConfig,
    pub final_mixer: HcMixLocalWorkletConfig,
    pub gdn: VllmBf16GdnSpecLocalWorkletConfig,
    /// QSA at the verify width (target layers and MTP step 0).
    pub qsa: VllmQsaAttnLocalWorkletConfig,
    /// QSA at one query row (MTP recurrent passes).
    pub qsa_recurrent: VllmQsaAttnLocalWorkletConfig,
    /// PLE after layer 0 (a combine is pending) and in layer 0.
    pub ple: PleLocalWorkletConfig,
    pub ple_first: PleLocalWorkletConfig,
    pub moe: VllmNvfp4MoeSharedStreamLocalWorkletConfig,
    /// `_mtp_hidden_buffer[:T].copy_(multi_hidden)`.
    pub mtp_hidden_copy: ElementwiseKernelConfig,
    /// The target's lm_head; the drafter reuses it as `draft_head`, which
    /// also takes the greedy argmax.
    pub head: SpecHeadLocalWorkletConfig,
    pub draft_head: SpecHeadLocalWorkletConfig,
    pub sample: SpecSampleLocalWorkletConfig,
    pub mtp_prelude: MtpFcPreludeLocalWorkletConfig,
    pub mtp_moe: MtpMoeConfig,
    pub mtp_moe_recurrent: MtpMoeConfig,
    pub prep: EnginePrepLocalWorkletConfig,
}

/// The MTP layer's MoE block, by the checkpoint's MTP expert precision.
#[derive(Clone, Debug)]
pub enum MtpMoeConfig {
    Fp8Block(VllmFp8MoeSharedStreamLocalWorkletConfig),
    Bf16(VllmBf16MoeSharedStreamLocalWorkletConfig),
}

#[derive(Clone, Debug)]
pub enum MtpMoeResolved {
    Fp8Block(VllmFp8MoeSharedStreamLocalWorkletResolved),
    Bf16(VllmBf16MoeSharedStreamLocalWorkletResolved),
}

impl MtpMoeConfig {
    fn resolve(&self) -> MtpMoeResolved {
        match self {
            Self::Fp8Block(c) => {
                MtpMoeResolved::Fp8Block(VllmFp8MoeSharedStreamLocalWorklet::resolve_config(c))
            }
            Self::Bf16(c) => {
                MtpMoeResolved::Bf16(VllmBf16MoeSharedStreamLocalWorklet::resolve_config(c))
            }
        }
    }
}

enum MtpMoe {
    Fp8Block(VllmFp8MoeSharedStreamLocalWorklet),
    Bf16(VllmBf16MoeSharedStreamLocalWorklet),
}

impl MtpMoe {
    fn build(
        name: String,
        r: &MtpMoeResolved,
        bridge: &PerfApiBridge,
    ) -> std::result::Result<Self, BuildError> {
        Ok(match r {
            MtpMoeResolved::Fp8Block(r) => {
                Self::Fp8Block(VllmFp8MoeSharedStreamLocalWorklet::build(name, r.clone(), bridge)?)
            }
            MtpMoeResolved::Bf16(r) => {
                Self::Bf16(VllmBf16MoeSharedStreamLocalWorklet::build(name, r.clone(), bridge)?)
            }
        })
    }

    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        match self {
            Self::Fp8Block(w) => w.compile(builder),
            Self::Bf16(w) => w.compile(builder),
        }
    }

    fn eval(&self, num_tokens: u32, ev: &mut Evaluator) {
        match self {
            Self::Fp8Block(w) => {
                w.eval(&VllmFp8MoeSharedStreamLocalWorkletInput { num_tokens }, ev)
            }
            Self::Bf16(w) => w.eval(num_tokens, ev),
        }
    }
}

/// Routed demand per MoE callable: the body at the verify width, the MTP
/// layer at the verify width (step 0) and at one row (recurrent passes).
pub struct Qwen4ExpDemand {
    pub body: ExpertDemand,
    pub mtp: ExpertDemand,
    pub mtp_recurrent: ExpertDemand,
}

pub fn build_configs(
    model: &Qwen4ExpModelCfg,
    parallel: &Qwen4ExpVllmParallel,
    demand: Qwen4ExpDemand,
) -> std::result::Result<Qwen4ExpVllmConfigs, BuildError> {
    if parallel.draft_tokens == 0 {
        return Err(fit_failed("an MTP deployment drafts at least one token"));
    }
    if model.mtp_layers != 1 {
        return Err(fit_failed(format!(
            "{} MTP layers; the modeled drafter cycles one",
            model.mtp_layers
        )));
    }
    let gpu = parallel.gpu_name.clone();
    let act = ACTIVATION_DTYPE.size_bytes();
    let streams = model.hc_count * model.hidden;
    let (kv_cache_layout, kv_block_size) = kv_cache_layout(model, parallel);
    let hc = |entry, use_combine| HcMixLocalWorkletConfig {
        hidden_size: model.hidden,
        hc_count: model.hc_count,
        hc_lowrank: model.hc_lowrank,
        entry,
        use_combine,
        dtype: ACTIVATION_DTYPE,
        gpu_name: gpu.clone(),
        hc_backends: VLLM_TRITON_BACKENDS.to_vec(),
        gemm_backends: GEMM_BACKENDS.to_vec(),
        // The shapes `SM100_DOWN_MIN_M` instantiates the tcgen05 kernels for
        // (four streams); the CuTe-DSL launches alone would leave larger M unfused.
        fused_backends: if model.hc_count == 4
            && [(2560, 320), (2048, 256)].contains(&(model.hidden, model.hc_lowrank))
        {
            HC_FUSED_BACKENDS.to_vec()
        } else {
            Vec::new()
        },
    };
    let qsa = |decode_query_len| VllmQsaAttnLocalWorkletConfig {
        hidden: model.hidden,
        num_q_heads: model.qsa_heads,
        num_kv_heads: model.qsa_kv_heads,
        head_dim: model.qsa_head_dim,
        rotary_dim: model.rotary_dim,
        // `--language-model-only` strips the multimodal RoPE sections.
        mrope: false,
        indexer_num_heads: model.indexer_heads,
        indexer_num_kv_heads: model.indexer_kv_heads,
        indexer_head_dim: model.indexer_head_dim,
        indexer_compress_ratio: model.indexer_compress_ratio,
        indexer_token_topk: model.indexer_token_topk,
        max_position_embeddings: model.max_position_embeddings,
        max_model_len: parallel.max_model_len,
        kv_block_size,
        num_speculative_tokens: parallel.draft_tokens,
        decode_query_len,
        activation_dtype: ACTIVATION_DTYPE,
        proj_dtype: ACTIVATION_DTYPE,
        kv_dtype: parallel.kv_cache_dtype.dtype(),
        indexer_kv_dtype: parallel.indexer_kv_dtype.dtype(),
        gpu_name: gpu.clone(),
        // vLLM d38892d99d on an FP8/BF16 KV cache: the indexer's q/k ride the
        // qkv GEMM (`fuse_indexer_projection`) and one `qsa_prepare` launch
        // replaces the q/k norm, the indexer prepare and the K/V append
        // (`use_fused_qsa_prepare`).
        fuse_indexer_projection: true,
        proj_gemm_backends: SKINNY_GEMM_BACKENDS.to_vec(),
        qsa_prepare_backends: VLLM_TRITON_BACKENDS.to_vec(),
        qk_norm_rope_backends: Vec::new(),
        indexer_prepare_backends: Vec::new(),
        indexer_logits_backends: VLLM_TRITON_BACKENDS.to_vec(),
        topk_backends: TOPK_BACKENDS.to_vec(),
        prefill_topk_backends: PREFILL_TOPK_BACKENDS.to_vec(),
        cooperative_topk_backends: Vec::new(),
        // FP8/BF16-KV attention expands the selected groups in-kernel; only an
        // NVFP4 KV cache (not modeled) runs the separate expand.
        index_expand_backends: Vec::new(),
        kv_append_backends: Vec::new(),
        attention_backends: VLLM_TRITON_BACKENDS.to_vec(),
        prefill_attention_backends: if flashinfer_qsa_supported(model, parallel) {
            FLASHINFER_QSA_PREFILL_BACKENDS.to_vec()
        } else {
            VLLM_TRITON_BACKENDS.to_vec()
        },
    };
    let ple = |pending_combine| PleLocalWorkletConfig {
        hidden_size: model.hidden,
        hc_count: model.hc_count,
        ngram_context_len: model.ngram_size - 1,
        heads_per_ngram: model.heads_per_ngram,
        ple_embed_dim: model.ple_embed_dim,
        table_rows: model.ple_table_rows,
        residency: parallel.ple_table_residency.as_str().to_string(),
        table_dtype: model.ple_table_dtype,
        conv_kernel_size: model.ple_conv_kernel,
        conv_dilation: model.ple_conv_dilation(),
        pending_combine,
        dtype: ACTIVATION_DTYPE,
        gpu_name: gpu.clone(),
        triton_backends: VLLM_TRITON_BACKENDS.to_vec(),
        gather_backends: match parallel.ple_table_residency {
            // `Qwen4ExpPLEPinnedHostEmbedding._lookup`: the fork's Triton UVA gather.
            PleTableResidency::HostUva => VLLM_TRITON_BACKENDS,
            // `Qwen4ExpPLEDeviceEmbedding`: `F.embedding` on an HBM table.
            PleTableResidency::Device => DEVICE_GATHER_BACKENDS,
        }
        .to_vec(),
        elementwise_backends: TORCH_BACKENDS.to_vec(),
        gemm_backends: GEMM_BACKENDS.to_vec(),
    };
    let shared = Bf16GatedSharedExpertLocalWorkletConfig {
        hidden: model.hidden.into(),
        intermediate: model.shared_expert_intermediate.into(),
        activation_dtype: ACTIVATION_DTYPE,
        gpu_name: gpu.clone(),
        gemm_backends: SKINNY_GEMM_BACKENDS.to_vec(),
        act_backends: SILU_AND_MUL_BACKENDS.to_vec(),
        sigmoid_backends: TORCH_BACKENDS.to_vec(),
        gate_mul_backends: STRIDED_COPY_BACKENDS.to_vec(),
    };
    let mtp_moe_fp8 = |expert_demand| VllmFp8MoeSharedStreamLocalWorkletConfig {
        hidden: model.hidden.into(),
        num_experts: model.num_experts.into(),
        activation_dtype: ACTIVATION_DTYPE,
        gpu_name: gpu.clone(),
        router_backends: SKINNY_GEMM_BACKENDS.to_vec(),
        scale_transpose_backends: STRIDED_COPY_BACKENDS.to_vec(),
        add_backends: TORCH_BACKENDS.to_vec(),
        shared: shared.clone(),
        routed: Glm53RoutedMoeLocalWorkletConfig {
            hidden: model.hidden.into(),
            moe_intermediate: model.moe_intermediate.into(),
            num_experts: model.num_experts.into(),
            ep_size: 1,
            top_k: model.experts_per_token,
            n_group: 0,
            topk_group: 0,
            routed_scaling_numerator: 1,
            routed_scaling_denominator: 1,
            precision: Glm53WeightPrecision::Fp8Block,
            routing_method: ROUTING_METHOD.into(),
            activation_dtype: ACTIVATION_DTYPE,
            gpu_name: gpu.clone(),
            quant_backends: QUANT_BACKENDS.to_vec(),
            fused_moe_backends: FP8_BLOCK_MOE_BACKENDS.to_vec(),
            expert_demand,
            folded_rank_position: 0,
        },
    };
    let mtp_moe_bf16 = |expert_demand| VllmBf16MoeSharedStreamLocalWorkletConfig {
        hidden: model.hidden.into(),
        num_experts: model.num_experts.into(),
        activation_dtype: ACTIVATION_DTYPE,
        gpu_name: gpu.clone(),
        router_backends: SKINNY_GEMM_BACKENDS.to_vec(),
        add_backends: TORCH_BACKENDS.to_vec(),
        shared: shared.clone(),
        shared_gate_add_in_combine: true,
        routed: Bf16MoeLocalWorkletConfig {
            hidden: model.hidden.into(),
            moe_intermediate: model.moe_intermediate.into(),
            num_experts: model.num_experts.into(),
            ep_size: 1,
            tp_size: 1,
            top_k: model.experts_per_token,
            dtype: ACTIVATION_DTYPE,
            gpu_name: gpu.clone(),
            moe_backends: BF16_MOE_BACKENDS.to_vec(),
            routing_method: ROUTING_METHOD.into(),
            n_group: 0,
            topk_group: 0,
            routed_scaling_numerator: 1,
            routed_scaling_denominator: 1,
            expert_demand,
            folded_rank_position: 0,
        },
    };
    let mtp_moe = |expert_demand| match model.mtp_experts {
        Qwen4ExpMtpExperts::Fp8Block(block) => {
            // The reused FP8 block callable quantizes activations per 128.
            assert_eq!(block, 128, "FP8 block MTP experts are modeled at block 128");
            MtpMoeConfig::Fp8Block(mtp_moe_fp8(expert_demand))
        }
        Qwen4ExpMtpExperts::Bf16 => MtpMoeConfig::Bf16(mtp_moe_bf16(expert_demand)),
    };
    let blocks_per_request = parallel.max_model_len.div_ceil(kv_block_size);
    let head = |greedy_argmax| SpecHeadLocalWorkletConfig {
        gpu_name: gpu.clone(),
        hidden: model.hidden.into(),
        vocab_size: model.vocab_size.into(),
        activation_dtype: ACTIVATION_DTYPE,
        lm_head_dtype: ACTIVATION_DTYPE,
        // `compute_logits` returns BF16 (the capture's `ArgMaxOps<BFloat16>`).
        logits_dtype: ACTIVATION_DTYPE,
        greedy_argmax,
        elementwise_backends: TORCH_BACKENDS.to_vec(),
        gemm_backends: SKINNY_GEMM_BACKENDS.to_vec(),
    };
    Ok(Qwen4ExpVllmConfigs {
        groups: layer_groups(model),
        embedding: EmbeddingRowGatherKernelConfig {
            backends: EMBEDDING_BACKENDS.to_vec(),
            gpu_name: gpu.clone(),
            num_heads: 1,
            head_dim: model.hidden,
            table_rows: model.vocab_size.into(),
            residency: DEVICE.to_string(),
            weight_dtype: ACTIVATION_DTYPE,
        },
        // `hidden.repeat` is a strided copy, priced at its output bytes.
        hidden_repeat: elementwise(STRIDED_COPY_BACKENDS, &gpu, streams * act, streams * act),
        hc_grouped: hc(HcMixEntry::GroupedNorm, true),
        hc_combine: hc(HcMixEntry::CombineNorm, true),
        final_mixer: hc(HcMixEntry::CombineNorm, false),
        gdn: VllmBf16GdnSpecLocalWorkletConfig {
            hidden: model.hidden,
            num_key_heads: model.gdn_key_heads,
            num_value_heads: model.gdn_value_heads,
            key_head_dim: model.gdn_key_head_dim,
            value_head_dim: model.gdn_value_head_dim,
            conv_kernel_size: model.gdn_conv_kernel,
            tokens_per_request: parallel.draft_tokens + 1,
            activation_dtype: ACTIVATION_DTYPE,
            conv_state_dtype: ACTIVATION_DTYPE,
            ssm_state_dtype: model.gdn_state_dtype,
            gpu_name: gpu.clone(),
            gemm_backends: SKINNY_GEMM_BACKENDS.to_vec(),
            torch_elementwise_backends: TORCH_BACKENDS.to_vec(),
            strided_copy_backends: STRIDED_COPY_BACKENDS.to_vec(),
            cat_backends: CAT_BACKENDS.to_vec(),
            indexed_row_copy_backends: INDEXED_ROW_COPY_BACKENDS.to_vec(),
            causal_conv_prefill_backends: VLLM_TRITON_BACKENDS.to_vec(),
            prefill_post_conv_backends: VLLM_TRITON_BACKENDS.to_vec(),
            chunk_delta_rule_backends: CHUNK_DELTA_RULE_BACKENDS.to_vec(),
            causal_conv_decode_backends: VLLM_TRITON_BACKENDS.to_vec(),
            sigmoid_gating_decode_backends: SIGMOID_GATING_DECODE_BACKENDS.to_vec(),
            fused_verify_backends: FUSED_VERIFY_BACKENDS.to_vec(),
            gated_rms_norm_backends: VLLM_TRITON_BACKENDS.to_vec(),
        },
        qsa: qsa(parallel.draft_tokens + 1),
        qsa_recurrent: qsa(1),
        ple: ple(true),
        ple_first: ple(false),
        moe: VllmNvfp4MoeSharedStreamLocalWorkletConfig {
            hidden: model.hidden.into(),
            num_experts: model.num_experts.into(),
            activation_dtype: ACTIVATION_DTYPE,
            gpu_name: gpu.clone(),
            router_backends: SKINNY_GEMM_BACKENDS.to_vec(),
            router_in_graph_penalty: Some(RouterInGraphPenalty {
                min_rows: ROUTER_SPLITK_MIN_ROWS,
                max_rows: ROUTER_SPLITK_MAX_ROWS,
                extra_ms: ROUTER_SPLITK_IN_GRAPH_PENALTY_US * 1e-3,
            }),
            add_backends: TORCH_BACKENDS.to_vec(),
            shared: shared.clone(),
            shared_gate_add_in_combine: true,
            routed: Nvfp4MoeLocalWorkletConfig {
                hidden: model.hidden.into(),
                moe_intermediate: model.moe_intermediate.into(),
                num_experts: model.num_experts.into(),
                ep_size: 1,
                tp_size: 1,
                top_k: model.experts_per_token,
                activation_dtype: ACTIVATION_DTYPE,
                gpu_name: gpu.clone(),
                quant_backends: QUANT_BACKENDS.to_vec(),
                moe_backends: NVFP4_MOE_BACKENDS.to_vec(),
                weight_format: DType::Nvfp4E2m1,
                activation_format: None,
                group_size: NVFP4_GROUP_SIZE,
                routing_method: ROUTING_METHOD.into(),
                n_group: 0,
                topk_group: 0,
                routed_scaling_numerator: 1,
                routed_scaling_denominator: 1,
                expert_demand: demand.body,
                folded_rank_position: 0,
            },
        },
        mtp_hidden_copy: elementwise(TORCH_BACKENDS, &gpu, streams * act, streams * act),
        head: head(false),
        draft_head: head(true),
        sample: SpecSampleLocalWorkletConfig {
            gpu_name: gpu.clone(),
            vocab_size: model.vocab_size.into(),
            logits_dtype: ACTIVATION_DTYPE,
            elementwise_backends: TRITON_ELEMENTWISE_BACKENDS.to_vec(),
        },
        mtp_prelude: MtpFcPreludeLocalWorkletConfig {
            gpu_name: gpu.clone(),
            hidden: model.hidden.into(),
            hc_count: model.hc_count,
            vocab_size: model.vocab_size.into(),
            activation_dtype: ACTIVATION_DTYPE,
            fc_dtype: ACTIVATION_DTYPE,
            embedding_backends: EMBEDDING_BACKENDS.to_vec(),
            rms_norm_backends: GEMMA_NORM_BACKENDS.to_vec(),
            // vLLM d38892d99d: `fused_pre_fc_norms_split` runs both norms in one launch.
            fused_norm_backends: VLLM_TRITON_BACKENDS.to_vec(),
            gemm_backends: GEMM_BACKENDS.to_vec(),
        },
        mtp_moe: mtp_moe(demand.mtp),
        mtp_moe_recurrent: mtp_moe(demand.mtp_recurrent),
        // Index rows the input build moves: per request a block-table row and
        // four int64 scalars (token, position, sequence length, query start);
        // per token its slot and its sparse-attention work slot; per request
        // the align pre-copy's state index pair.
        prep: EnginePrepLocalWorkletConfig {
            gpu_name: gpu.clone(),
            input_prep_bytes_per_request: UnitBytes {
                input: blocks_per_request * INT32_BYTES + 4 * INT64_BYTES,
                output: blocks_per_request * INT32_BYTES + 4 * INT64_BYTES,
            },
            qsa_metadata_bytes_per_token: UnitBytes {
                input: INT64_BYTES,
                output: 2 * INT64_BYTES,
            },
            mamba_align_precopy_bytes_per_request: UnitBytes {
                input: 2 * INT32_BYTES,
                output: 2 * INT32_BYTES,
            },
            elementwise_backends: TRITON_ELEMENTWISE_BACKENDS.to_vec(),
            // The c1 trace (job 29969) runs 57 eager kernels per step outside the
            // graphs besides the target LM head: ~28 torch index / elementwise /
            // reduce launches and ~29 small Triton kernels (rejection sampler, input
            // build, Mamba align). The five leaves above stand for about five of them.
            eager_launches: EagerLaunches {
                count: EAGER_STEP_LAUNCHES,
            },
            eager_launch_backends: TORCH_BACKENDS.to_vec(),
        },
        kv_cache_layout,
        model: model.clone(),
        parallel: parallel.clone(),
    })
}

/// `qsa_flashinfer.is_flashinfer_qsa_supported` on an SM100 GPU: whether the
/// prefill rows run FlashInfer's token-sparse prefill rather than the Triton
/// kernel with the prefill launch table.
fn flashinfer_qsa_supported(model: &Qwen4ExpModelCfg, parallel: &Qwen4ExpVllmParallel) -> bool {
    let block_topk = model.indexer_token_topk / model.indexer_compress_ratio;
    matches!(
        parallel.kv_cache_dtype.dtype(),
        DType::Bf16 | DType::Fp8E4m3
    ) && [4, 8, 16, 32, 64, 128].contains(&model.indexer_compress_ratio)
        && [64, 128, 192, 256].contains(&model.qsa_head_dim)
        && block_topk <= 512
        && FLASHINFER_QSA_GROUP_SIZE * (model.qsa_heads / model.qsa_kv_heads) <= 128
}

/// One request's cache in vLLM's hybrid allocator, and the hybrid block.
///
/// The block is the smallest multiple of the attention kernel block whose QSA
/// KV page holds the largest mamba page (the GDN state, `conv_kernel - 1 + k`
/// conv taps plus the SSM state). Every KV-cache group shares one block-id
/// pool whose stride is the widest group's page: the QSA layers' KV and
/// compressed index keys (the target's and the MTP layer's). The GDN layers
/// split into groups of at most that many layers, each spending one stride
/// per block; the PLE conv state and the raw-key ring (never prefix-cached)
/// take a stride each. A recurrent state keeps `1 + k` blocks (the running
/// state and one per speculative token); L5 adds align mode's previous-step
/// block to vLLM's concurrency estimate only, since a running request frees
/// it the step after it crosses a block.
fn kv_cache_layout(
    model: &Qwen4ExpModelCfg,
    parallel: &Qwen4ExpVllmParallel,
) -> (KvCacheLayout, u32) {
    let act = u64::from(ACTIVATION_DTYPE.size_bytes());
    let k = u64::from(parallel.draft_tokens);
    let attn_layers = u64::from(model.layer_count(Qwen4ExpMixer::Qsa) + model.mtp_layers);
    let gdn_layers = u64::from(model.layer_count(Qwen4ExpMixer::Gdn));
    let ple_layers = model.ple_layers.len() as u64;
    let ratio = u64::from(model.indexer_compress_ratio);
    let kv_page = gqa_kv_bytes_per_token(
        1,
        u64::from(model.qsa_kv_heads),
        u64::from(model.qsa_head_dim),
        u64::from(model.qsa_head_dim),
        u64::from(parallel.kv_cache_dtype.dtype().size_bytes()),
        1,
    );
    // FP8 index keys carry no scales (`indexer_qsa.py:147-175`).
    let index_entry = u64::from(model.indexer_kv_heads * model.indexer_head_dim)
        * u64::from(parallel.indexer_kv_dtype.dtype().size_bytes());
    let ssm = u64::from(model.gdn_state_dtype.size_bytes());
    let mut gdn_state =
        u64::from(model.gdn_conv_channels()) * (u64::from(model.gdn_conv_kernel - 1) + k) * act
            + u64::from(model.gdn_value_heads * model.gdn_key_head_dim * model.gdn_value_head_dim)
                * ssm;
    // ReplaySSM appends the `(d, k, g)` input rings of `B + 1 + k` rows (the
    // live and current verify windows) and two int32 ring trackers; `d` and
    // `k` take the SSM state dtype, `g` is fp32
    // (`mamba_utils.py` `gated_delta_net_state_shape` / `_dtype`).
    if let Some(buffer_len) = parallel.replayssm_buffer_len {
        let rows = u64::from(buffer_len) + 1 + k;
        let v_heads = u64::from(model.gdn_value_heads);
        gdn_state += v_heads * rows * u64::from(model.gdn_value_head_dim) * ssm
            + u64::from(model.gdn_key_heads) * rows * u64::from(model.gdn_key_head_dim) * ssm
            + v_heads * rows * 4
            + 2 * u64::from(INT32_BYTES);
    }
    let ple_state = u64::from(model.hc_count * model.hidden)
        * (u64::from(model.ple_conv_state_len()) + k)
        * act;
    let block_tokens =
        hybrid_attention_block_tokens(KERNEL_BLOCK_TOKENS, gdn_state.max(ple_state), kv_page);
    let block = u64::from(block_tokens);
    let stride = attn_layers * (block * kv_page + block.div_ceil(ratio) * index_entry);
    // The raw-key ring, BF16 (`common/qsa_cache.py` `CircularBufferSpec`).
    let ring = u64::from(ring_tokens(
        model.indexer_compress_ratio,
        parallel.draft_tokens,
    )) * u64::from(model.indexer_head_dim)
        * act;
    // vLLM keeps a state block per draft token (`num_speculative_blocks`)
    // unless ReplaySSM verifies the whole window off one checkpoint
    // (`abstract.py` `get_mamba_num_speculative_blocks`). With prefix caching
    // every mamba group also reserves a prefill-checkpoint block in the
    // estimate (`num_prefill_checkpoint_blocks`).
    let copies = if parallel.replayssm_buffer_len.is_some() {
        1
    } else {
        1 + parallel.draft_tokens
    };
    let mut layout = KvCacheLayout::new()
        .with_part(KvCachePart::per_token("qsa_kv", attn_layers * kv_page))
        .with_part(KvCachePart::compressed(
            "qsa_index",
            model.indexer_compress_ratio,
            attn_layers * index_entry,
        ))
        .with_part(
            KvCachePart::per_request("qsa_ring", attn_layers * ring)
                .padded_to(stride)
                .not_prefix_reusable(),
        )
        .with_part(
            KvCachePart::per_request("gdn_state", gdn_layers * gdn_state)
                .padded_to(gdn_layers.div_ceil(attn_layers) * stride)
                .with_copies(copies)
                .with_prefill_checkpoint_copies(PREFILL_CHECKPOINT_BLOCKS),
        );
    if ple_layers > 0 {
        layout = layout.with_part(
            KvCachePart::per_request("ple_conv", ple_layers * ple_state)
                .padded_to(ple_layers.div_ceil(attn_layers) * stride)
                .with_copies(copies)
                .with_prefill_checkpoint_copies(PREFILL_CHECKPOINT_BLOCKS),
        );
    }
    let layout = layout.with_engine(EngineOverhead {
        block_tokens: Some(block_tokens),
        fixed_device_bytes: 0,
    });
    (layout, block_tokens)
}

#[derive(Clone, Debug)]
pub struct Qwen4ExpVllmResolved {
    pub raw_cfg: Qwen4ExpVllmConfigs,
    pub hc_grouped: HcMixLocalWorkletResolved,
    pub hc_combine: HcMixLocalWorkletResolved,
    pub final_mixer: HcMixLocalWorkletResolved,
    pub gdn: VllmBf16GdnSpecLocalWorkletResolved,
    pub qsa: VllmQsaAttnLocalWorkletResolved,
    pub qsa_recurrent: VllmQsaAttnLocalWorkletResolved,
    pub ple: PleLocalWorkletResolved,
    pub ple_first: PleLocalWorkletResolved,
    pub moe: VllmNvfp4MoeSharedStreamLocalWorkletResolved,
    pub head: SpecHeadLocalWorkletResolved,
    pub draft_head: SpecHeadLocalWorkletResolved,
    pub sample: SpecSampleLocalWorkletResolved,
    pub mtp_prelude: MtpFcPreludeLocalWorkletResolved,
    pub mtp_moe: MtpMoeResolved,
    pub mtp_moe_recurrent: MtpMoeResolved,
    pub prep: EnginePrepLocalWorkletResolved,
}

pub fn resolve_configs(cfgs: &Qwen4ExpVllmConfigs) -> Qwen4ExpVllmResolved {
    Qwen4ExpVllmResolved {
        hc_grouped: HcMixLocalWorklet::resolve_config(&cfgs.hc_grouped),
        hc_combine: HcMixLocalWorklet::resolve_config(&cfgs.hc_combine),
        final_mixer: HcMixLocalWorklet::resolve_config(&cfgs.final_mixer),
        gdn: VllmBf16GdnSpecLocalWorklet::resolve_config(&cfgs.gdn),
        qsa: VllmQsaAttnLocalWorklet::resolve_config(&cfgs.qsa),
        qsa_recurrent: VllmQsaAttnLocalWorklet::resolve_config(&cfgs.qsa_recurrent),
        ple: PleLocalWorklet::resolve_config(&cfgs.ple),
        ple_first: PleLocalWorklet::resolve_config(&cfgs.ple_first),
        moe: VllmNvfp4MoeSharedStreamLocalWorklet::resolve_config(&cfgs.moe),
        head: SpecHeadLocalWorklet::resolve_config(&cfgs.head),
        draft_head: SpecHeadLocalWorklet::resolve_config(&cfgs.draft_head),
        sample: SpecSampleLocalWorklet::resolve_config(&cfgs.sample),
        mtp_prelude: MtpFcPreludeLocalWorklet::resolve_config(&cfgs.mtp_prelude),
        mtp_moe: cfgs.mtp_moe.resolve(),
        mtp_moe_recurrent: cfgs.mtp_moe_recurrent.resolve(),
        prep: EnginePrepLocalWorklet::resolve_config(&cfgs.prep),
        raw_cfg: cfgs.clone(),
    }
}

/// One forward pass as every layer sees it: the target pass, MTP step 0 (the
/// same rows) or a recurrent endpoint pass.
#[derive(Clone, Debug)]
struct Pass {
    /// Rows the graph pieces run: the token count padded to the next captured
    /// size, or the real count above the largest.
    padded: u32,
    /// A FULL-graph replay: the eager breaks run at `padded` too.
    full_graph: bool,
    /// The compiled pieces replay a captured graph: the step fits the largest
    /// capture size, FULL or PIECEWISE.
    graph_replay: bool,
    /// `(cached prefix, new tokens)` of each prefill request.
    prefills: Vec<(u32, u32)>,
    /// Final context of each full-width verify (or recurrent decode) request.
    decode_kv_lens: Vec<u32>,
    /// Query rows of each full-width decode request.
    query_len: u32,
    /// `(resident prefix, rows)` of each verify the scheduler clipped at
    /// `max_model_len`. QSA's uniform-decode split makes it a prefill; the GDN
    /// and PLE conv metadata keep it a spec decode while it carries a draft
    /// (one row: a non-spec decode).
    clipped: Vec<(u32, u32)>,
}

impl Pass {
    fn new(
        sizes: &[u32],
        prefills: Vec<(u32, u32)>,
        decode_kv_lens: Vec<u32>,
        query_len: u32,
        clipped: Vec<(u32, u32)>,
    ) -> Self {
        let tokens = prefills.iter().map(|&(_, new)| new).sum::<u32>()
            + query_len * decode_kv_lens.len() as u32
            + clipped.iter().map(|&(_, rows)| rows).sum::<u32>();
        let padded = graph_padded_tokens(sizes, tokens);
        // A clipped row breaks the uniform verify batch the FULL graph needs.
        let full_graph = prefills.is_empty()
            && clipped.is_empty()
            && sizes.last().is_some_and(|&largest| padded <= largest)
            && padded.is_multiple_of(query_len);
        let graph_replay = sizes.last().is_some_and(|&largest| padded <= largest);
        Self {
            padded,
            full_graph,
            graph_replay,
            prefills,
            decode_kv_lens,
            query_len,
            clipped,
        }
    }

    fn tokens(&self) -> u32 {
        self.prefill_tokens()
            + self.query_len * self.decode_kv_lens.len() as u32
            + self.clipped.iter().map(|&(_, rows)| rows).sum::<u32>()
    }

    fn prefill_tokens(&self) -> u32 {
        self.prefills.iter().map(|&(_, new)| new).sum()
    }

    /// The step as the GDN and PLE conv metadata class it: `(spec requests,
    /// spec rows, one-row non-spec decodes)`. A clipped verify that still
    /// carries a draft is a spec request at its real rows.
    fn mamba_decodes(&self) -> (u32, u32, u32) {
        let full = self.decode_kv_lens.len() as u32;
        let (mut spec, mut spec_rows, mut single) = (full, self.query_len * full, 0);
        for &(_, rows) in &self.clipped {
            if rows > 1 {
                spec += 1;
                spec_rows += rows;
            } else {
                single += 1;
            }
        }
        (spec, spec_rows, single)
    }

    /// Rows of an eager break.
    fn eager_rows(&self) -> u32 {
        if self.full_graph {
            self.padded
        } else {
            self.tokens()
        }
    }

    fn qsa_input(&self) -> VllmQsaAttnLocalWorkletInput {
        VllmQsaAttnLocalWorkletInput {
            padded_tokens: self.padded,
            full_graph: self.full_graph,
            prefill_chunks: self.prefills.iter().chain(&self.clipped).copied().collect(),
            decode_kv_lens: self.decode_kv_lens.clone(),
        }
    }

    fn gdn_input(&self) -> VllmBf16GdnSpecLocalWorkletInput {
        let (spec_decodes, spec_tokens, single) = self.mamba_decodes();
        let mut prefill_lengths: Vec<u32> = self.prefills.iter().map(|&(_, new)| new).collect();
        // Beside spec decodes a one-row decode is a one-token prefill
        // (`gdn_attn.py`); alone it takes the plain decode path, which the
        // worklet does not model, so it is priced as that one-token prefill.
        let non_spec_decodes = if spec_decodes > 0 {
            single
        } else {
            prefill_lengths.extend(std::iter::repeat_n(1, single as usize));
            0
        };
        VllmBf16GdnSpecLocalWorkletInput {
            padded_tokens: self.padded,
            prefill_lengths,
            spec_decodes,
            spec_tokens,
            non_spec_decodes,
            graph_replay: self.graph_replay,
        }
    }

    fn ple_input(&self) -> PleLocalWorkletInput {
        let (spec_requests, spec_tokens, decode_requests) = self.mamba_decodes();
        PleLocalWorkletInput {
            graph_rows: self.padded,
            eager_rows: self.eager_rows(),
            decode_requests,
            spec_requests,
            spec_query_len: self.query_len,
            spec_tokens,
            prefill_requests: self.prefills.len() as u32,
            prefill_tokens: self.prefill_tokens(),
        }
    }
}

enum Mixer {
    Gdn(VllmBf16GdnSpecLocalWorklet),
    Qsa(VllmQsaAttnLocalWorklet),
}

/// One built layer group: the leaves of a single layer of its shape.
struct LayerGroup {
    label: String,
    layers: Vec<u32>,
    ple: Option<PleLocalWorklet>,
    attn_mix: HcMixLocalWorklet,
    mixer: Mixer,
    mlp_mix: HcMixLocalWorklet,
    moe: VllmNvfp4MoeSharedStreamLocalWorklet,
}

impl LayerGroup {
    fn build(
        name: &str,
        group: &Qwen4ExpLayerGroup,
        r: &Qwen4ExpVllmResolved,
        bridge: &PerfApiBridge,
    ) -> std::result::Result<Self, BuildError> {
        let p = format!("{name}.{}", group.label);
        Ok(Self {
            label: group.label.clone(),
            layers: group.layers.clone(),
            ple: match group.ple {
                PleSlot::None => None,
                PleSlot::First => Some(&r.ple_first),
                PleSlot::AfterCombine => Some(&r.ple),
            }
            .map(|resolved| PleLocalWorklet::build(format!("{p}.ple"), resolved.clone(), bridge))
            .transpose()?,
            attn_mix: HcMixLocalWorklet::build(
                format!("{p}.attn_hc"),
                match group.attn_entry {
                    HcMixEntry::GroupedNorm => r.hc_grouped.clone(),
                    HcMixEntry::CombineNorm => r.hc_combine.clone(),
                },
                bridge,
            )?,
            mixer: match group.mixer {
                Qwen4ExpMixer::Gdn => Mixer::Gdn(VllmBf16GdnSpecLocalWorklet::build(
                    format!("{p}.gdn"),
                    r.gdn.clone(),
                    bridge,
                )?),
                Qwen4ExpMixer::Qsa => Mixer::Qsa(VllmQsaAttnLocalWorklet::build(
                    format!("{p}.qsa"),
                    r.qsa.clone(),
                    bridge,
                )?),
            },
            mlp_mix: HcMixLocalWorklet::build(format!("{p}.mlp_hc"), r.hc_combine.clone(), bridge)?,
            moe: VllmNvfp4MoeSharedStreamLocalWorklet::build(
                format!("{p}.moe"),
                r.moe.clone(),
                bridge,
            )?,
        })
    }

    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let mut layer = Vec::with_capacity(5);
        if let Some(ple) = &self.ple {
            layer.push(ple.compile(builder));
        }
        layer.push(self.attn_mix.compile(builder));
        layer.push(match &self.mixer {
            Mixer::Gdn(gdn) => gdn.compile(builder),
            Mixer::Qsa(qsa) => qsa.compile(builder),
        });
        layer.push(self.mlp_mix.compile(builder));
        layer.push(self.moe.compile(builder));
        CostNode::Labeled {
            label: format!("{} layers {:?}", self.label, self.layers),
            child: Box::new(CostNode::Scale {
                n: self.layers.len() as u32,
                child: Box::new(CostNode::Sum(layer)),
            }),
        }
    }

    fn eval(&self, pass: &Pass, ev: &mut Evaluator) {
        let prev = ev.set_graph_overlap(graph_overlap());
        self.eval_in_graph(pass, ev);
        ev.set_graph_overlap(prev);
    }

    fn eval_in_graph(&self, pass: &Pass, ev: &mut Evaluator) {
        let rows = HcMixLocalWorkletInput {
            num_tokens: pass.padded,
        };
        if let Some(ple) = &self.ple {
            ple.eval(&pass.ple_input(), ev);
        }
        self.attn_mix.eval(&rows, ev);
        match &self.mixer {
            Mixer::Gdn(gdn) => gdn.eval(&pass.gdn_input(), ev),
            Mixer::Qsa(qsa) => qsa.eval(&pass.qsa_input(), ev),
        }
        self.mlp_mix.eval(&rows, ev);
        self.moe.eval(
            &VllmNvfp4MoeSharedStreamLocalWorkletInput {
                num_tokens: pass.padded,
            },
            ev,
        );
    }
}

/// The target forward pass: every decoder layer, the final mixer, the MTP
/// hidden copy, the head and the rejection sampler.
struct Qwen4ExpTargetForward {
    embedding: Op<EmbeddingRowGatherKernel>,
    hidden_repeat: Op<ElementwiseKernel>,
    groups: Vec<LayerGroup>,
    final_mixer: HcMixLocalWorklet,
    mtp_hidden_copy: Op<ElementwiseKernel>,
    head: SpecHeadLocalWorklet,
    sample: SpecSampleLocalWorklet,
}

impl Qwen4ExpTargetForward {
    fn build(
        name: &str,
        r: &Qwen4ExpVllmResolved,
        bridge: &PerfApiBridge,
    ) -> std::result::Result<Self, BuildError> {
        let cfg = &r.raw_cfg;
        Ok(Self {
            embedding: atomic(
                name,
                "embedding",
                cfg.embedding.clone(),
                EmbeddingRowGatherKernel::build,
                bridge,
            )?,
            hidden_repeat: atomic(
                name,
                "hidden_repeat",
                cfg.hidden_repeat.clone(),
                ElementwiseKernel::build,
                bridge,
            )?,
            groups: cfg
                .groups
                .iter()
                .map(|group| LayerGroup::build(name, group, r, bridge))
                .collect::<std::result::Result<Vec<_>, _>>()?,
            final_mixer: HcMixLocalWorklet::build(
                format!("{name}.final_mixer"),
                r.final_mixer.clone(),
                bridge,
            )?,
            mtp_hidden_copy: atomic(
                name,
                "mtp_hidden_copy",
                cfg.mtp_hidden_copy.clone(),
                ElementwiseKernel::build,
                bridge,
            )?,
            head: SpecHeadLocalWorklet::build(format!("{name}.head"), r.head.clone(), bridge)?,
            sample: SpecSampleLocalWorklet::build(
                format!("{name}.sample"),
                r.sample.clone(),
                bridge,
            )?,
        })
    }

    fn compile_children(&self, builder: &mut CostTreeBuilder) -> Vec<CostNode> {
        let mut children = vec![
            self.embedding.compile(builder),
            self.hidden_repeat.compile(builder),
        ];
        children.extend(self.groups.iter().map(|group| group.compile(builder)));
        children.push(self.final_mixer.compile(builder));
        children.push(self.mtp_hidden_copy.compile(builder));
        children.push(self.head.compile(builder));
        children.push(self.sample.compile(builder));
        children
    }

    fn eval(&self, batch: &NormalizedBatch, ev: &mut Evaluator) {
        let pass = &batch.target;
        let rows = pass.padded;
        push_or_zero(
            &self.embedding,
            EmbeddingRowGatherKernelInput { num_tokens: rows },
            false,
            ev,
        );
        push_or_zero(
            &self.hidden_repeat,
            ElementwiseKernelInput { num_tokens: rows },
            false,
            ev,
        );
        for group in &self.groups {
            group.eval(pass, ev);
        }
        let prev = ev.set_graph_overlap(graph_overlap());
        self.final_mixer
            .eval(&HcMixLocalWorkletInput { num_tokens: rows }, ev);
        ev.set_graph_overlap(prev);
        push_or_zero(
            &self.mtp_hidden_copy,
            ElementwiseKernelInput { num_tokens: rows },
            false,
            ev,
        );
        // The rejection sampler reads the logits unreduced.
        self.head.eval(
            &SpecHeadLocalWorkletInput {
                rows: batch.logits_rows,
            },
            ev,
        );
        self.sample.eval(
            &SpecSampleLocalWorkletInput {
                logits_rows: batch.logits_rows,
                requests: batch.request_count,
            },
            ev,
        );
    }
}

/// One MTP forward pass: prelude, the QSA decoder layer with its own indexer
/// and FP8-block or BF16 experts, the final mixer and the greedy head (the target's
/// lm_head) on the request endpoints.
struct MtpPass {
    prelude: MtpFcPreludeLocalWorklet,
    /// Its pending combine injects the embedding with unit weight.
    attn_mix: HcMixLocalWorklet,
    qsa: VllmQsaAttnLocalWorklet,
    mlp_mix: HcMixLocalWorklet,
    moe: MtpMoe,
    final_mixer: HcMixLocalWorklet,
    head: SpecHeadLocalWorklet,
}

impl MtpPass {
    fn build(
        p: &str,
        r: &Qwen4ExpVllmResolved,
        qsa: &VllmQsaAttnLocalWorkletResolved,
        moe: &MtpMoeResolved,
        bridge: &PerfApiBridge,
    ) -> std::result::Result<Self, BuildError> {
        Ok(Self {
            prelude: MtpFcPreludeLocalWorklet::build(
                format!("{p}.prelude"),
                r.mtp_prelude.clone(),
                bridge,
            )?,
            attn_mix: HcMixLocalWorklet::build(
                format!("{p}.attn_hc"),
                r.hc_combine.clone(),
                bridge,
            )?,
            qsa: VllmQsaAttnLocalWorklet::build(format!("{p}.qsa"), qsa.clone(), bridge)?,
            mlp_mix: HcMixLocalWorklet::build(format!("{p}.mlp_hc"), r.hc_combine.clone(), bridge)?,
            moe: MtpMoe::build(format!("{p}.moe"), moe, bridge)?,
            final_mixer: HcMixLocalWorklet::build(
                format!("{p}.final_mixer"),
                r.final_mixer.clone(),
                bridge,
            )?,
            head: SpecHeadLocalWorklet::build(format!("{p}.head"), r.draft_head.clone(), bridge)?,
        })
    }

    fn compile(&self, builder: &mut CostTreeBuilder) -> CostNode {
        CostNode::Sum(vec![
            self.prelude.compile(builder),
            self.attn_mix.compile(builder),
            self.qsa.compile(builder),
            self.mlp_mix.compile(builder),
            self.moe.compile(builder),
            self.final_mixer.compile(builder),
            self.head.compile(builder),
        ])
    }

    fn eval(&self, pass: &Pass, endpoints: u32, ev: &mut Evaluator) {
        let prev = ev.set_graph_overlap(graph_overlap());
        self.eval_in_graph(pass, endpoints, ev);
        ev.set_graph_overlap(prev);
    }

    fn eval_in_graph(&self, pass: &Pass, endpoints: u32, ev: &mut Evaluator) {
        let rows = pass.padded;
        self.prelude
            .eval(&MtpFcPreludeLocalWorkletInput { batch_tokens: rows }, ev);
        let mix = HcMixLocalWorkletInput { num_tokens: rows };
        self.attn_mix.eval(&mix, ev);
        self.qsa.eval(&pass.qsa_input(), ev);
        self.mlp_mix.eval(&mix, ev);
        self.moe.eval(rows, ev);
        self.final_mixer.eval(&mix, ev);
        self.head
            .eval(&SpecHeadLocalWorkletInput { rows: endpoints }, ev);
    }
}

/// The MTP proposer: one pass over the target's whole scheduled batch, then
/// one pass per further drafted position over the request endpoints, compiled
/// once and folded `draft_tokens - 1` times.
struct MtpDraftStage {
    step_0: MtpPass,
    recurrent: Option<MtpPass>,
    recurrent_count: u32,
}

impl MtpDraftStage {
    fn compile(&self, builder: &mut CostTreeBuilder, name: &str) -> CostNode {
        let mut passes = vec![CostNode::Labeled {
            label: format!("{name}.mtp.step_0 [whole-batch pass]"),
            child: Box::new(self.step_0.compile(builder)),
        }];
        if let Some(recurrent) = &self.recurrent {
            passes.push(CostNode::Labeled {
                label: format!(
                    "{name}.mtp.recurrent [request-endpoint pass; {} steps]",
                    self.recurrent_count
                ),
                child: Box::new(CostNode::Scale {
                    n: self.recurrent_count,
                    child: Box::new(recurrent.compile(builder)),
                }),
            });
        }
        CostNode::Sum(passes)
    }

    fn eval(&self, batch: &NormalizedBatch, ev: &mut Evaluator) {
        self.step_0.eval(&batch.target, batch.request_count, ev);
        if let Some(recurrent) = &self.recurrent {
            recurrent.eval(&batch.recurrent, batch.request_count, ev);
        }
    }
}

/// Qwen4Exp on one GPU with its MTP layer as a real drafter.
pub struct Qwen4ExpVllmSpeculativeModel {
    pub name: String,
    target: Qwen4ExpTargetForward,
    /// `None` when `what_if.draft_stage_us` prices the drafter instead.
    draft: Option<MtpDraftStage>,
    prep: EnginePrepLocalWorklet,
    what_if: Qwen4ExpWhatIf,
    /// Runs of each slot's leaf per step (the layer folds), for launch counts.
    slot_multiplicity: Vec<u32>,
    draft_tokens: u32,
    max_model_len: u32,
    /// Sorted, deduplicated capture sizes.
    cudagraph_capture_sizes: Vec<u32>,
    kv_cache_layout: KvCacheLayout,
    /// GDN layer count when ReplaySSM is on, else `None`.
    replayssm_gdn_layers: Option<u32>,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
}

pub fn build(
    name: String,
    resolved: Qwen4ExpVllmResolved,
    bridge: &PerfApiBridge,
) -> std::result::Result<Qwen4ExpVllmSpeculativeModel, BuildError> {
    let cfg = &resolved.raw_cfg;
    let n = name.as_str();
    let draft_tokens = cfg.parallel.draft_tokens;
    let recurrent_count = draft_tokens - 1;
    let what_if = cfg.parallel.what_if.clone();
    let mtp_drafts = what_if.draft_stage_us.is_empty();
    let eager = what_if.execution_mode == Qwen4ExpExecutionMode::Eager;
    let mut model = Qwen4ExpVllmSpeculativeModel {
        target: Qwen4ExpTargetForward::build(n, &resolved, bridge)?,
        what_if,
        slot_multiplicity: Vec::new(),
        draft: if !mtp_drafts {
            None
        } else {
            Some(MtpDraftStage {
            step_0: MtpPass::build(
                &format!("{n}.mtp.step_0"),
                &resolved,
                &resolved.qsa,
                &resolved.mtp_moe,
                bridge,
            )?,
            recurrent: (recurrent_count > 0)
                .then(|| {
                    MtpPass::build(
                        &format!("{n}.mtp.recurrent"),
                        &resolved,
                        &resolved.qsa_recurrent,
                        &resolved.mtp_moe_recurrent,
                        bridge,
                    )
                })
                .transpose()?,
            recurrent_count,
        })
        },
        prep: EnginePrepLocalWorklet::build(format!("{n}.prep"), resolved.prep.clone(), bridge)?,
        draft_tokens,
        max_model_len: cfg.parallel.max_model_len,
        // `--enforce-eager` captures nothing, so nothing is padded.
        cudagraph_capture_sizes: if eager {
            Vec::new()
        } else {
            let mut sizes = cfg.parallel.cudagraph_capture_sizes.clone();
            sizes.sort_unstable();
            sizes.dedup();
            sizes
        },
        kv_cache_layout: cfg.kv_cache_layout.clone(),
        replayssm_gdn_layers: cfg
            .parallel
            .replayssm_buffer_len
            .map(|_| cfg.model.layer_count(Qwen4ExpMixer::Gdn)),
        cost_flat: Vec::new(),
        n_slots: 0,
        name,
    };
    let tree = model.cost_tree();
    model.cost_flat = tree.flatten();
    model.n_slots = tree.n_slots();
    model.slot_multiplicity = CostTree::slot_multiplicity(&model.cost_flat, model.n_slots);
    Ok(model)
}

impl Qwen4ExpVllmSpeculativeModel {
    pub fn cost_tree(&self) -> CostTree {
        let mut builder = CostTreeBuilder::new();
        let mut children = self.target.compile_children(&mut builder);
        if let Some(draft) = &self.draft {
            children.push(CostNode::Labeled {
                label: format!("MTP layer [{}-deep draft]", self.draft_tokens),
                child: Box::new(draft.compile(&mut builder, &self.name)),
            });
        }
        children.push(self.prep.compile(&mut builder));
        let drafter = if self.draft.is_some() { "MTP" } else { "table drafter" };
        let execution = match self.what_if.execution_mode {
            Qwen4ExpExecutionMode::Vllm => String::new(),
            mode => format!("; execution={mode:?}"),
        };
        let root = CostNode::Labeled {
            label: format!(
                "{} (Qwen4ExpVllmSpeculativeModel) [local (1 GPU); {} draft tokens={}; \
                 verify width={}; timing_context<={}{}]",
                self.name,
                drafter,
                self.draft_tokens,
                self.draft_tokens + 1,
                self.max_model_len,
                execution
            ),
            child: Box::new(CostNode::Sum(children)),
        };
        builder.finish(root)
    }

    fn normalize(
        &self,
        input: &SpeculativeArchInput,
    ) -> std::result::Result<NormalizedBatch, String> {
        normalize_speculative_input(
            input,
            self.draft_tokens,
            self.max_model_len,
            &self.cudagraph_capture_sizes,
        )
    }

    fn eval_checked(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        let batch = self.normalize(batch).unwrap_or_else(|reason| {
            panic!("invalid Qwen4ExpVllmSpeculativeModel input: {reason}")
        });
        slots.clear();
        slots.resize(self.n_slots, LeafMetrics::ZERO);
        let mut evaluator = match inputs {
            Some(inputs) => Evaluator::with_inputs(slots, inputs),
            None => Evaluator::new(slots),
        };
        if let Some(overlap) = self.what_if.overlap_override() {
            evaluator.override_graph_overlap(overlap);
        }
        self.target.eval(&batch, &mut evaluator);
        if let Some(draft) = &self.draft {
            draft.eval(&batch, &mut evaluator);
        }
        self.prep.eval(
            &EnginePrepLocalWorkletInput {
                requests: batch.request_count,
                tokens: batch.target.tokens(),
            },
            &mut evaluator,
        );
        assert_eq!(
            evaluator.filled(),
            self.n_slots,
            "eval must fill every compiled slot"
        );
        let mut total = CostTree::aggregate(&self.cost_flat, slots, scratch);
        // Step-level terms with no kernel to hang on: the batch-dependent part of
        // the sampler and input prep, then the host floor of a prefill-bearing
        // step (the device idles until the host has launched the eager layers).
        let (extra_sampler_ms, host_floor_ms) = step_host_terms(&batch);
        let replay_ms = self.replayssm_gdn_layers.map_or(0.0, |layers| {
            replayssm_step_ms(
                batch.target.mamba_decodes().0,
                layers,
                batch.target.prefill_tokens() > 0,
            )
        });
        let draft_ms = if self.draft.is_none() {
            (interp_us(&self.what_if.draft_stage_us, batch.request_count as f32).max(0.0)
                + self.what_if.draft_stage_us_per_target_token * batch.target.tokens() as f32)
                / 1000.0
        } else {
            0.0
        };
        let launches = self.launches(slots);
        total.m.time_ms = self.what_if.step_time_ms(
            total.m.time_ms + extra_sampler_ms + replay_ms + draft_ms,
            host_floor_ms,
            launches,
            &batch,
        );
        total
    }

    /// Kernel launches of the step just evaluated: every leaf that ran,
    /// times its layer fold. A leaf that launches several kernels counts once,
    /// so this undercounts a little (the eager per-launch cost was fitted to
    /// a launch count of the same kind).
    fn launches(&self, slots: &[LeafMetrics]) -> u32 {
        slots
            .iter()
            .zip(&self.slot_multiplicity)
            .filter(|(leaf, _)| leaf.m.time_ms > 0.0)
            .map(|(_, &n)| n)
            .sum()
    }
}

impl SpeculativeUnifiedModel for Qwen4ExpVllmSpeculativeModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        self.normalize(batch).map(|_| ())
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn max_model_len(&self) -> u32 {
        self.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        1
    }

    fn cost_log_manifest(&self) -> CostManifest {
        self.cost_tree().manifest()
    }

    fn eval_speculative_iter(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
    ) -> LeafMetrics {
        self.eval_checked(batch, slots, scratch, None)
    }

    fn eval_speculative_iter_with_inputs(
        &self,
        batch: &SpeculativeArchInput,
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

/// One speculative iteration, lowered to the passes it runs.
#[derive(Clone, Debug)]
struct NormalizedBatch {
    /// The target verify pass; MTP step 0 runs the same rows.
    target: Pass,
    /// Prefill and verify requests alike.
    request_count: u32,
    /// Rows the target head scores: one per prefill request and every verify row.
    logits_rows: u32,
    /// The recurrent passes' shape: one row per request at its context
    /// advanced by the mean advance of the folded passes, rounded up.
    recurrent: Pass,
}

fn normalize_speculative_input(
    input: &SpeculativeArchInput,
    draft_tokens: u32,
    max_model_len: u32,
    sorted_capture_sizes: &[u32],
) -> std::result::Result<NormalizedBatch, String> {
    // The compiled tree assumes one depth; another would bill the wrong rows.
    if input.draft_tokens != draft_tokens {
        return Err(format!(
            "input draft_tokens {} must match model draft_tokens {draft_tokens}",
            input.draft_tokens
        ));
    }
    let [group] = input.groups.as_slice() else {
        return Err(format!(
            "expected exactly one attention group, got {}",
            input.groups.len()
        ));
    };
    let verify_width = draft_tokens + 1;
    let mut prefill_tokens = 0_u32;
    let mut endpoints =
        Vec::with_capacity(group.prefill_chunk_pairs.len() + group.decode_requests.len());
    for (request, &(prefix, append)) in group.prefill_chunk_pairs.iter().enumerate() {
        if append == 0 {
            return Err(format!("prefill request {request} append must be nonzero"));
        }
        let context = prefix
            .checked_add(append)
            .ok_or_else(|| format!("prefill request {request} context overflows u32"))?;
        if context > max_model_len {
            return Err(format!(
                "prefill request {request} context {context} exceeds max_model_len {max_model_len}"
            ));
        }
        prefill_tokens = prefill_tokens
            .checked_add(append)
            .ok_or("prefill token sum overflows u32")?;
        endpoints.push(context);
    }
    if group.prefill_tokens != prefill_tokens {
        return Err(format!(
            "prefill_tokens {} must equal append sum {prefill_tokens}",
            group.prefill_tokens
        ));
    }
    let mut decode_kv_lens = Vec::with_capacity(group.decode_requests.len());
    let mut clipped_verifies = Vec::new();
    let mut decode_tokens = 0_u32;
    for (request, decode) in group.decode_requests.iter().enumerate() {
        // A full verify window runs the uniform-width decode kernels;
        // acceptance truncates the output after this compute, not the compute.
        // Only a request at max_model_len verifies fewer rows. That ragged row
        // leaves the uniform-decode graph; QSA prices it on its varlen prefill
        // path as `(resident, rows)`, the GDN and PLE conv layers as the spec
        // (or one-row decode) request vLLM classes it as ([`Pass::clipped`]).
        // Such steps are rare (the last verifies of a request ending within
        // `draft_tokens` of the limit).
        let clipped = decode
            .check_verify_row(draft_tokens, max_model_len)
            .map_err(|reason| format!("decode request {request}: {reason}"))?;
        decode_tokens = decode_tokens
            .checked_add(decode.query_len)
            .ok_or("decode token sum overflows u32")?;
        endpoints.push(decode.kv_len);
        if clipped {
            clipped_verifies.push((decode.kv_len - decode.query_len, decode.query_len));
        } else {
            decode_kv_lens.push(decode.kv_len);
        }
    }
    if group.decode_tokens != decode_tokens {
        return Err(format!(
            "decode_tokens {} must equal query_len sum {decode_tokens}",
            group.decode_tokens
        ));
    }
    let total = prefill_tokens
        .checked_add(decode_tokens)
        .ok_or("batch token sum overflows u32")?;
    if group.batch_tokens != total {
        return Err(format!(
            "batch_tokens {} must equal prefill+decode {total}",
            group.batch_tokens
        ));
    }
    if total == 0 {
        return Err("an iteration must carry at least one token".into());
    }
    let request_count = group.request_count();
    // Recurrent pass i runs after i drafted positions; the fold bills one
    // evaluation at the mean advance of passes 1..=draft_tokens-1, rounded up.
    let mean_advance = draft_tokens.div_ceil(2);
    let recurrent_contexts = endpoints
        .iter()
        .map(|&context| context.saturating_add(mean_advance).min(max_model_len))
        .collect();
    Ok(NormalizedBatch {
        target: Pass::new(
            sorted_capture_sizes,
            group.prefill_chunk_pairs.clone(),
            decode_kv_lens,
            verify_width,
            clipped_verifies,
        ),
        request_count,
        logits_rows: group.prefill_chunk_pairs.len() as u32 + decode_tokens,
        recurrent: Pass::new(
            sorted_capture_sizes,
            Vec::new(),
            recurrent_contexts,
            1,
            Vec::new(),
        ),
    })
}

fn fit_failed(reason: impl Into<String>) -> BuildError {
    BuildError::FitFailed {
        kind: ARCH_KIND,
        reason: reason.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::contract::{SpeculativeArchGroupInput, SpeculativeDecodeInput};
    use crate::timing::routing::RoutingDistribution;
    use std::path::Path;

    fn model_cfg() -> Qwen4ExpModelCfg {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("model/config/qwen3_8_flash_next_nvfp4.json");
        Qwen4ExpModelCfg::from_json(&path).unwrap()
    }

    /// The capture's FULL_AND_PIECEWISE sizes at chunk 2048: 1, 2, 4, 8..256
    /// by 8, then 272..2048 by 16.
    fn capture_sizes() -> Vec<u32> {
        let mut sizes = vec![1, 2, 4];
        sizes.extend((8..=256).step_by(8));
        sizes.extend((272..=2048).step_by(16));
        sizes
    }

    fn parallel() -> Qwen4ExpVllmParallel {
        Qwen4ExpVllmParallel {
            max_model_len: 131072,
            gpu_name: "NVIDIA B200".into(),
            cudagraph_capture_sizes: capture_sizes(),
            draft_tokens: 3,
            kv_cache_dtype: Qwen4ExpCacheDtype::Fp8,
            indexer_kv_dtype: Qwen4ExpCacheDtype::Fp8,
            ple_table_residency: PleTableResidency::HostUva,
            replayssm_buffer_len: None,
            what_if: Qwen4ExpWhatIf::default(),
        }
    }

    fn demand() -> Qwen4ExpDemand {
        let uniform = || ExpertDemand::popularity(&RoutingDistribution::uniform(512), 1);
        Qwen4ExpDemand {
            body: uniform(),
            mtp: uniform(),
            mtp_recurrent: uniform(),
        }
    }

    fn built() -> Qwen4ExpVllmSpeculativeModel {
        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let configs = build_configs(&model_cfg(), &parallel(), demand()).unwrap();
        build("unified".into(), resolve_configs(&configs), &bridge).unwrap()
    }

    fn step(prefills: Vec<(u32, u32)>, decodes: Vec<u32>) -> SpeculativeArchInput {
        let prefill_tokens = prefills.iter().map(|&(_, a)| a).sum::<u32>();
        let decode_tokens = 4 * decodes.len() as u32;
        SpeculativeArchInput {
            draft_tokens: 3,
            groups: vec![SpeculativeArchGroupInput {
                batch_tokens: prefill_tokens + decode_tokens,
                prefill_tokens,
                decode_tokens,
                prefill_chunk_pairs: prefills,
                decode_requests: decodes
                    .into_iter()
                    .map(|kv_len| SpeculativeDecodeInput {
                        kv_len,
                        query_len: 4,
                    })
                    .collect(),
                total_kv_len: 0,
            }],
            tokens_per_source_rank: Vec::new(),
        }
    }

    fn normalize(input: &SpeculativeArchInput) -> std::result::Result<NormalizedBatch, String> {
        normalize_speculative_input(input, 3, 131072, &capture_sizes())
    }

    /// Layer 0, the PLE layer 1, 34 more GDN layers and 12 QSA layers.
    #[test]
    fn layers_fold_one_one_thirty_four_twelve() {
        let groups = layer_groups(&model_cfg());
        let summary: Vec<(String, usize, HcMixEntry, PleSlot)> = groups
            .into_iter()
            .map(|g| (g.label, g.layers.len(), g.attn_entry, g.ple))
            .collect();
        use HcMixEntry::*;
        assert_eq!(
            summary,
            [
                ("gdn_first".to_string(), 1, GroupedNorm, PleSlot::None),
                ("gdn_ple".to_string(), 1, GroupedNorm, PleSlot::AfterCombine),
                ("gdn".to_string(), 34, CombineNorm, PleSlot::None),
                ("qsa".to_string(), 12, CombineNorm, PleSlot::None),
            ]
        );
    }

    #[test]
    fn configs_derive_the_profiled_shapes() {
        let c = build_configs(&model_cfg(), &parallel(), demand()).unwrap();
        let r = resolve_configs(&c);
        assert_eq!(r.hc_combine.down.n.get(), 336);
        assert_eq!(r.final_mixer.down.n.get(), 320);
        assert_eq!((r.gdn.qkvz.n.get(), r.gdn.ba.n.get()), (16384, 96));
        assert!(r.gdn.fused_verify);
        // qkv 13312 plus the fused indexer q/k (4 heads + 1 key of 128).
        assert_eq!(r.qsa.qkv_proj.n.get(), 13952);
        assert!(r.qsa.qsa_prepare.is_some() && r.qsa.index_qk_proj.is_none());
        assert_eq!(r.qsa.attention.attn_prefill_cfg.backends, ["flashinfer_ts"]);
        assert_eq!(r.qsa.indexer.topk_decode.logits_row_stride.get(), 32800);
        assert_eq!(c.qsa.kv_block_size, 3200);
        assert_eq!(
            (c.qsa.decode_query_len, c.qsa_recurrent.decode_query_len),
            (4, 1)
        );
        assert_eq!((r.ple.lookup.num_heads, r.ple.lookup.head_dim), (16, 160));
        assert_eq!(r.ple.lookup.table_rows, 320_001_536);
        assert_eq!(r.ple.raw_cfg.conv_dilation, 3);
        assert!(r.ple.combine.is_some() && r.ple_first.combine.is_none());
        assert_eq!(r.head.lm_head.n.get(), 248320);
        assert_eq!(r.moe.routed.fused_moe.routing_method, "renormalize_naive");
        assert_eq!(c.hidden_repeat.output_bytes_per_token.get(), 20480);
    }

    /// The layers vLLM builds with `maybe_use_skinny_gemm` take its exact-M skinny
    /// dispatch; the HC and PLE projections do not.
    #[test]
    fn skinny_gemm_backend_covers_exactly_the_skinny_layers() {
        let c = build_configs(&model_cfg(), &parallel(), demand()).unwrap();
        let skinny = ["vllm_skinny_linear"];
        assert_eq!(c.gdn.gemm_backends, skinny);
        assert_eq!(c.qsa.proj_gemm_backends, skinny);
        assert_eq!(c.moe.router_backends, skinny);
        assert_eq!(c.moe.shared.gemm_backends, skinny);
        assert_eq!(c.head.gemm_backends, skinny);
        assert_eq!(c.draft_head.gemm_backends, skinny);
        assert_eq!(c.hc_combine.gemm_backends, ["torch_linear_vllm"]);
        assert_eq!(c.ple.gemm_backends, ["torch_linear_vllm"]);
    }

    /// The pinned host table is gathered by the fork's UVA kernel; a device
    /// table by `F.embedding`.
    #[test]
    fn the_ple_gather_follows_the_table_residency() {
        let host = build_configs(&model_cfg(), &parallel(), demand()).unwrap();
        assert_eq!(host.ple.gather_backends, ["vllm_triton"]);
        let device = Qwen4ExpVllmParallel {
            ple_table_residency: PleTableResidency::Device,
            ..parallel()
        };
        let device = build_configs(&model_cfg(), &device, demand()).unwrap();
        assert_eq!(device.ple.gather_backends, ["torch"]);
        assert_eq!(device.ple.residency, "device");
    }

    #[test]
    fn padding_follows_the_graph_mode() {
        let shape = |input: SpeculativeArchInput| {
            let b = normalize(&input).unwrap();
            (
                b.target.padded,
                b.target.full_graph,
                b.target.eager_rows(),
                b.recurrent.padded,
                b.recurrent.full_graph,
            )
        };
        // 5 verify requests: 20 rows replay the 24-row FULL graph.
        assert_eq!(shape(step(vec![], vec![4096; 5])), (24, true, 24, 8, true));
        // A prefill makes the step piecewise: eager breaks at the real rows.
        assert_eq!(
            shape(step(vec![(0, 1536)], vec![4096; 128])),
            (2048, false, 2048, 136, true)
        );
        assert_eq!(
            shape(step(vec![(0, 1500)], vec![4096; 2])),
            (1520, false, 1508, 4, true)
        );
        // Past the largest captured size a step runs eagerly, unpadded.
        assert_eq!(
            shape(step(vec![(0, 8192)], vec![])),
            (8192, false, 8192, 1, true)
        );
        let b = normalize(&step(vec![(100, 28)], vec![131072, 64])).unwrap();
        assert_eq!(b.recurrent.decode_kv_lens, [130, 131072, 66]);
        assert_eq!((b.request_count, b.logits_rows), (3, 9));
    }

    #[test]
    fn a_verify_clipped_at_the_model_limit_runs_as_a_varlen_row() {
        // Two rows of a request at 131069 resident keys leave its sampled
        // position at 131071. They cannot join the uniform 4-row verify graph:
        // the step runs piecewise.
        let mut input = step(vec![], vec![4096; 5]);
        let group = &mut input.groups[0];
        group.decode_requests.push(SpeculativeDecodeInput {
            kv_len: 131071,
            query_len: 2,
        });
        group.decode_tokens += 2;
        group.batch_tokens += 2;
        let b = normalize(&input).unwrap();
        assert!(b.target.prefills.is_empty());
        assert_eq!(b.target.clipped, [(131069, 2)]);
        assert_eq!(b.target.decode_kv_lens, [4096; 5]);
        assert_eq!(b.target.tokens(), 22);
        assert!(!b.target.full_graph);
        // QSA sees a prefill; GDN and the PLE conv a sixth, shorter spec decode.
        assert_eq!(b.target.qsa_input().prefill_chunks, [(131069, 2)]);
        let gdn = b.target.gdn_input();
        assert!(gdn.prefill_lengths.is_empty());
        assert_eq!((gdn.spec_decodes, gdn.spec_tokens), (6, 22));
        let ple = b.target.ple_input();
        assert_eq!(
            (ple.spec_requests, ple.spec_tokens, ple.prefill_requests),
            (6, 22, 0)
        );
        assert_eq!((b.request_count, b.logits_rows), (6, 22));
        assert_eq!(b.recurrent.decode_kv_lens.len(), 6);
        built().check_input(&input).unwrap();
    }

    /// A lone one-row verify carries no draft: the PLE conv's plain decode,
    /// and on GDN the one-token chunk standing in for the unmodeled plain
    /// decode path.
    /// The sampler/prep term is zero at one request (c1 unchanged) and linear
    /// past it; only a step with prefill and decode rows has a host floor.
    #[test]
    fn step_host_terms_scale_with_requests_and_floor_only_mixed_steps() {
        let decode = |n: usize| normalize(&step(vec![], vec![4096; n])).unwrap();
        assert_eq!(step_host_terms(&decode(1)), (0.0, 0.0));
        let (extra, floor) = step_host_terms(&decode(129));
        assert!((extra - 128.0 * 5.75 / 1000.0).abs() < 1e-6);
        assert_eq!(floor, 0.0);
        let mixed = normalize(&step(vec![(0, 140)], vec![4096; 3])).unwrap();
        let (_, floor) = step_host_terms(&mixed);
        // 17.0 ms + 11 x 0.36 ms base, 0.31 us x 140 prefill tokens, no decode slope.
        assert!((floor - (20.96 + 0.0434)).abs() < 1e-3, "{floor}");
        // No decode rows: no floor (T8: a 128-token chunk alone is 9.1 ms).
        let lone = normalize(&step(vec![(0, 128)], vec![])).unwrap();
        assert_eq!(step_host_terms(&lone).1, 0.0);
    }

    /// Only a decode-only step idles between steps; the gap follows the T3
    /// knots and is flat past 128 requests.
    #[test]
    fn decode_steps_carry_the_t3_inter_step_gap() {
        let decode = |n: usize| normalize(&step(vec![], vec![4096; n])).unwrap();
        for (n, us) in [(1, 70.0), (8, 138.0), (32, 158.0), (128, 174.0), (256, 174.0)] {
            let ms = decode_step_gap_ms(&decode(n));
            assert!((ms * 1000.0 - us).abs() < 1e-2, "{n}: {ms}");
        }
        let mid = decode_step_gap_ms(&decode(20)) * 1000.0;
        assert!(mid > 138.0 && mid < 158.0, "{mid}");
        let mixed = normalize(&step(vec![(0, 140)], vec![4096; 3])).unwrap();
        assert_eq!(decode_step_gap_ms(&mixed), 0.0);
    }

    /// A mixed step is the longer of the host floor and its GPU time (no host
    /// time past the GPU time, T8); a decode-only step adds its gap instead.
    #[test]
    fn mixed_steps_are_their_gpu_time_or_the_host_floor() {
        let mixed = normalize(&step(vec![(0, 1500)], vec![4096; 130])).unwrap();
        let (_, floor) = step_host_terms(&mixed);
        assert!((step_time_ms(36.0, floor, &mixed) - 36.0).abs() < 1e-4);
        assert!((step_time_ms(20.0, floor, &mixed) - floor).abs() < 1e-4);
        let decode = normalize(&step(vec![], vec![4096; 8])).unwrap();
        assert!((step_time_ms(5.5, 0.0, &decode) - 5.638).abs() < 1e-4);
    }

    /// The execution-mode what-ifs only swap the host side: `full_graph`
    /// drops the mixed-step floor, `megakernel` also the inter-step gap, and
    /// `eager` is the longer of the GPU time and launches x host cost.
    #[test]
    fn execution_modes_swap_only_the_host_terms() {
        let mixed = normalize(&step(vec![(0, 1500)], vec![4096; 130])).unwrap();
        let decode = normalize(&step(vec![], vec![4096; 8])).unwrap();
        let (_, floor) = step_host_terms(&mixed);
        let mode = |execution_mode| Qwen4ExpWhatIf {
            execution_mode,
            ..Default::default()
        };
        let vllm = mode(Qwen4ExpExecutionMode::Vllm);
        assert_eq!(vllm.step_time_ms(20.0, floor, 0, &mixed), step_time_ms(20.0, floor, &mixed));
        let full = mode(Qwen4ExpExecutionMode::FullGraph);
        assert!((full.step_time_ms(20.0, floor, 0, &mixed) - 20.0).abs() < 1e-4);
        assert!((full.step_time_ms(5.5, 0.0, 0, &decode) - 5.638).abs() < 1e-4);
        let mega = mode(Qwen4ExpExecutionMode::Megakernel);
        assert_eq!(mega.step_time_ms(5.5, 0.0, 0, &decode), 5.5);
        let eager = mode(Qwen4ExpExecutionMode::Eager);
        // 1000 launches x 20.4 us = 20.4 ms > 5.5 ms of GPU time.
        assert!((eager.step_time_ms(5.5, 0.0, 1000, &decode) - 20.4).abs() < 1e-3);
        assert_eq!(eager.step_time_ms(30.0, floor, 1000, &mixed), 30.0);
    }

    #[test]
    fn draft_stage_table_is_validated_and_replaces_the_mtp_stage() {
        let bad = |t: Vec<(f32, f32)>| Qwen4ExpWhatIf {
            draft_stage_us: t,
            ..Default::default()
        };
        assert!(bad(vec![(1.0, 100.0)]).check().is_err());
        assert!(bad(vec![(8.0, 100.0), (1.0, 50.0)]).check().is_err());
        assert!(bad(vec![(1.0, 100.0), (64.0, 400.0)]).check().is_ok());

        let bridge = PerfApiBridge::new_uninit_for_test();
        bridge.enable_enumerate();
        let mut p = parallel();
        p.what_if = bad(vec![(1.0, 100.0), (64.0, 400.0)]);
        let configs = build_configs(&model_cfg(), &p, demand()).unwrap();
        let table = build("unified".into(), resolve_configs(&configs), &bridge).unwrap();
        let mtp = built();
        assert!(table.draft.is_none());
        assert!(table.n_slots < mtp.n_slots, "the MTP leaves are gone");
        assert_eq!(table.slot_multiplicity.len(), table.n_slots);
    }

    #[test]
    fn a_lone_one_row_verify_is_a_plain_decode() {
        let mut input = step(vec![], vec![]);
        let group = &mut input.groups[0];
        group.decode_requests.push(SpeculativeDecodeInput {
            kv_len: 131071,
            query_len: 1,
        });
        group.decode_tokens += 1;
        group.batch_tokens += 1;
        let b = normalize(&input).unwrap();
        let gdn = b.target.gdn_input();
        assert_eq!(
            (
                gdn.prefill_lengths.as_slice(),
                gdn.spec_decodes,
                gdn.non_spec_decodes
            ),
            (&[1][..], 0, 0)
        );
        let ple = b.target.ple_input();
        assert_eq!((ple.decode_requests, ple.spec_requests), (1, 0));
        built().check_input(&input).unwrap();
    }

    #[test]
    fn normalization_rejects_malformed_batches() {
        let mut wrong_depth = step(vec![], vec![64]);
        wrong_depth.draft_tokens = 2;
        assert!(normalize(&wrong_depth).is_err());
        let mut ragged = step(vec![], vec![64]);
        ragged.groups[0].decode_requests[0].query_len = 3;
        assert!(normalize(&ragged).is_err());
        assert!(normalize(&step(vec![], vec![3])).is_err());
        assert!(normalize(&step(vec![], vec![131073])).is_err());
        assert!(normalize(&step(vec![(131000, 100)], vec![])).is_err());
        assert!(normalize(&step(vec![(0, 0)], vec![])).is_err());
        assert!(normalize(&step(vec![], vec![])).is_err());
        let mut miscounted = step(vec![], vec![64]);
        miscounted.groups[0].decode_tokens = 1;
        assert!(normalize(&miscounted).is_err());
    }

    #[test]
    fn the_manifest_names_every_component() {
        let model = built();
        for input in [
            step(vec![], vec![4096; 5]),
            step(vec![(0, 1536)], vec![4096; 128]),
            step(vec![(0, 8192)], vec![]),
            step(vec![(126976, 2048)], vec![]),
        ] {
            model.check_input(&input).unwrap();
        }
        let names: Vec<String> = model
            .cost_log_manifest()
            .slots
            .into_iter()
            .map(|slot| slot.name)
            .collect();
        assert_eq!(names.len(), model.n_slots);
        for name in [
            "unified.embedding",
            "unified.gdn_first.attn_hc.grouped_norm",
            "unified.gdn_ple.ple.hc_combine",
            "unified.gdn_ple.ple.lookup",
            "unified.gdn.gdn.verify_recurrent_norm",
            "unified.qsa.qsa.o_proj",
            "unified.qsa.moe.routed.fused_moe",
            "unified.final_mixer.down",
            "unified.head.lm_head",
            "unified.sample.logits_stats",
            "unified.mtp.step_0.prelude.fc_hidden",
            "unified.mtp.step_0.moe.routed.fused_moe",
            "unified.mtp.recurrent.qsa.o_proj",
            "unified.mtp.recurrent.head.logits_reduce",
            "unified.prep.input_prep",
        ] {
            assert!(names.iter().any(|n| n == name), "{name}");
        }
        assert!(!names.iter().any(|n| n.starts_with("unified.gdn_first.ple")));
    }

    /// The necessary-work maps name exactly the compiled locations (one GPU: no
    /// collectives). A one-token draft compiles no recurrent MTP pass, so it
    /// takes its own map.
    #[test]
    fn necessary_work_maps_cover_the_compiled_locations() {
        for (draft_tokens, file, slots) in [
            (
                3,
                include_str!(
                    "../../../model/work/location_maps/qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative_unified.json"
                ),
                348,
            ),
            (
                1,
                include_str!(
                    "../../../model/work/location_maps/qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative_single_draft_unified.json"
                ),
                296,
            ),
        ] {
            let mut layout = parallel();
            layout.draft_tokens = draft_tokens;
            let bridge = PerfApiBridge::new_uninit_for_test();
            bridge.enable_enumerate();
            let configs = build_configs(&model_cfg(), &layout, demand()).unwrap();
            let model = build("unified".into(), resolve_configs(&configs), &bridge).unwrap();
            let actual: std::collections::BTreeSet<String> = model
                .cost_log_manifest()
                .slots
                .into_iter()
                .map(|slot| slot.name)
                .collect();
            assert_eq!(actual.len(), slots);
            let map: serde_json::Value = serde_json::from_str(file).unwrap();
            assert_eq!(map["arch_types"][0], ARCH_KIND);
            let mapped: std::collections::BTreeSet<String> = map["locations"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| row["location"].as_str().unwrap().to_string())
                .collect();
            assert_eq!(actual, mapped, "draft_tokens = {draft_tokens}");
        }
    }

    #[test]
    fn kv_cache_layout_reproduces_the_logged_hybrid_block() {
        let (layout, block) = kv_cache_layout(&model_cfg(), &parallel());
        assert_eq!(block, 3200);
        // 13 QSA layers (12 + MTP) at 1024 B/token FP8 KV plus 32 B/token index.
        assert_eq!(layout.per_token_bytes(), 13 * (1024 + 32));
        let gdn = layout.parts.iter().find(|p| p.name == "gdn_state").unwrap();
        assert_eq!(gdn.bytes_per_entry, 36 * 3_268_608);
        assert_eq!(gdn.overhead.padded_bytes_per_entry, Some(3 * 43_929_600));
        let ring = layout.parts.iter().find(|p| p.name == "qsa_ring").unwrap();
        assert_eq!(ring.bytes_per_entry, 26_624);
        assert!(!ring.prefix_reusable);
        let ple = layout.parts.iter().find(|p| p.name == "ple_conv").unwrap();
        assert_eq!(ple.bytes_per_entry, 245_760);
        // "Padding mamba page size by 0.25%".
        let padding = 100.0 * (f64::from(3200 * 1024) / 3_268_608.0 - 1.0);
        assert!((padding - 0.25).abs() < 0.005, "{padding}");
    }

    /// Upstream main d38892d99d's logged pools at chunk 2048, prefix caching
    /// on (baseline runs 29732 / 29743). Off: "Extended KV cache to 1945
    /// blocks" of 3,200 tokens, "29.47x" (3,862,652 tokens). The estimate
    /// charges one request 41 KV blocks, 3 x 6 GDN, 6 PLE (held + align +
    /// prefill checkpoint) and 1 ring block (66); a running request holds
    /// 3 x 4 GDN and 4 PLE, so a short one holds 18: 108 at once, the measured
    /// peak. ReplaySSM: 1619 blocks of 3,840 tokens, "33.73x" (4,420,949
    /// tokens); 35 KV + 3 x 3 + 3 + 1 = 48 in the estimate, and a short
    /// request holds 6 (256 running hold 1536 blocks: the logged 94.9%).
    #[test]
    fn kv_cache_layout_reproduces_vllms_logged_concurrency() {
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * 2048),
            prefix_caching: true,
            ..Default::default()
        };
        let replay = Qwen4ExpVllmParallel {
            replayssm_buffer_len: Some(16),
            ..parallel()
        };
        for (parallel, stride, blocks, logged_tokens, held) in [
            (parallel(), 43_929_600u64, 1945u64, 3_862_652.0, 18u64),
            (replay, 52_715_520, 1619, 4_420_949.0, 6),
        ] {
            let (layout, block_tokens) = kv_cache_layout(&model_cfg(), &parallel);
            assert_eq!(u64::from(block_tokens) * 13_312 + u64::from(block_tokens) / 4 * 1_664, stride);
            let accounting = KvAccounting::resolve(&layout, options, blocks * stride).unwrap();
            let unit = accounting.bytes_per_unit();
            assert_eq!(accounting.capacity_units() * unit / stride, blocks);
            let concurrency = accounting.concurrency_at(131072);
            let logged = logged_tokens / 131_072.0;
            assert!(
                (concurrency / logged - 1.0).abs() < 0.001,
                "{block_tokens}: {concurrency} vs {logged}"
            );
            assert_eq!(accounting.held_while_running(256, 1) * unit, held * stride);
            assert_eq!(accounting.needed_to_admit(256) * unit, held * stride);
        }
    }

    /// The 35B checkpoint's logged pools (vLLM d38892d99d, 1x B200, 133.5 GiB
    /// KV budget, prefix caching on; T2 gaps run, `block_math.py`). Off:
    /// blocks of 2,176 tokens, 5580 of them, "64.88x" (8,504,439 tokens), 86
    /// blocks per max-length request (61 KV + 4 x 6 mamba + 1). ReplaySSM:
    /// 2,688-token blocks, 4516, "72.84x" (9,547,115 tokens), 62 blocks
    /// (49 + 4 x 3 + 1): no state block per draft token.
    #[test]
    fn kv_cache_layout_reproduces_35b_logged_capacity() {
        use crate::worker::kv::{KvAccounting, KvAccountingOptions};
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/config/qwen4_35b_a3b_nvfp4.json");
        let model = Qwen4ExpModelCfg::from_json(&path).unwrap();
        let options = KvAccountingOptions {
            max_in_flight_tokens: Some(2 * 2048),
            prefix_caching: true,
            ..Default::default()
        };
        let replay = Qwen4ExpVllmParallel {
            replayssm_buffer_len: Some(16),
            ..parallel()
        };
        for (parallel, tokens, blocks, logged_tokens) in [
            (parallel(), 2176u32, 5580u64, 8_504_439.0),
            (replay, 2688, 4516, 9_547_115.0),
        ] {
            let (layout, block_tokens) = kv_cache_layout(&model, &parallel);
            assert_eq!(block_tokens, tokens);
            let stride = 11 * (u64::from(tokens) * 1024 + u64::from(tokens) / 4 * 128);
            let accounting = KvAccounting::resolve(&layout, options, blocks * stride).unwrap();
            let concurrency = accounting.concurrency_at(131072);
            let logged = logged_tokens / 131_072.0;
            assert!(
                (concurrency / logged - 1.0).abs() < 0.001,
                "{block_tokens}: {concurrency} vs {logged}"
            );
        }
    }

    /// ReplaySSM's step term hits every measured pair: the GDN-attributable
    /// delta of a decode-only step is 30 x per-layer delta + per-step extras
    /// (T2 one request; chat c16 / c64 / c128 / c256 `replayssm_rows_c256`
    /// Table 3), the extras alone are linear, and a mixed step saves the
    /// Triton sigmoid-gating core instead of the fused kernel.
    #[test]
    fn replayssm_step_term_follows_the_measured_pairs() {
        let us = |r, mixed| replayssm_step_ms(r, 30, mixed) * 1000.0;
        assert_eq!(replayssm_step_ms(0, 30, false), 0.0);
        for (r, delta, extras) in [
            (1, 1.5, 23.0),
            (16, 0.1, 174.0),
            (64, -18.9, 659.0),
            (128, -64.9, 1307.0),
            (256, -150.0, 2583.0),
        ] {
            let want = 30.0 * delta + extras;
            assert!((us(r, false) - want).abs() < 1e-2, "R={r}: {} vs {want}", us(r, false));
        }
        // Table 3 GDN-attributable column: +183 / +112 / -627 / -1918 us.
        for (r, want) in [(16, 177.0), (64, 92.0), (128, -640.0), (256, -1917.0)] {
            assert!((us(r, false) - want).abs() < 30.0, "R={r}");
        }
        // Between knots the curve is monotone: the saving steepens with R.
        assert!(us(96, false) < us(64, false) && us(192, false) < us(128, false));
        // Past the last knot it continues the end segment.
        assert!(us(300, false) < us(256, false));
        // Mixed step at 127 requests: the trace's -2.7 ms (Table 5: sigmoid
        // gating 8744 vs verify 4624 + materialize 1059 + copies 240 + 104).
        let mixed = us(127, true);
        assert!((mixed + 2400.0).abs() < 400.0, "{mixed}");
        assert!(us(127, true) < us(127, false) - 1000.0);
    }
}
