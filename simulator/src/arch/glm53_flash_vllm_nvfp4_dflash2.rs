//! GLM-5.3-Flash NVFP4 under data-parallel attention and expert-parallel MoE
//! ([`Glm53FlashDpAttnEpModel`]) verifying a DFlash2 block-parallel proposer
//! (`incoai/GLM-5.3-Flash-DFlash2`: five GQA layers, hidden 4096, block 8),
//! one TP1 proposer per attention DP rank.
//!
//! # The verify pass
//!
//! A verify step scores `draft_tokens + 1` query rows per resident request,
//! and the target, compiled at that verify width, takes each request once
//! with that many rows at its final context. Each kernel bills the work it
//! does on them:
//!
//! - the DSA indexer scores a request's rows in one DeepGEMM paged MQA-logits
//!   group (`next_n` = width), reading the request's index keys once; top-k,
//!   sparse MLA and every projection run per row;
//! - KDA verifies per position by default (`kda_spec_verify:
//!   recurrent_per_position`, the fork's GLM path): the verify stores a state
//!   per row and nothing is committed. Under `recoverssm` the verify reads the
//!   request's checkpoint state once and caches a correction and a key/gate
//!   vector per row, and a commit folds the accepted rows into the state with
//!   one read and one write. vLLM commits once per KDA KV-cache group (9, 9, 8
//!   and 8 layers), and the commit of a rank's requests costs their mean
//!   committed rows (the target token plus the accepted drafts);
//! - MoE routing groups the request's consecutive rows (`verify_width` of the
//!   expert demand).
//!
//! Nothing here was aligned against a speculative Flash capture.
//!
//! # The fork as it runs
//!
//! The selector's defaults are the vLLM fork's deployment: per-position KDA
//! verify on an fp32 state pool, the router gate once per layer on GateLinear,
//! no routed-input copy, the DSA glue as the fork's launch list, FA4 over the
//! fp8 draft cache at 32 splits, no sparse-MLA layout copies, and the shared
//! expert on vLLM's aux stream beside the routed chain at the overlap fitted
//! to the fork's MoE block ([`Glm53FlashDflash2Kernels::moe_shared_overlap`]).
//! Where a worklet takes a kernel choice, [`VLLM_FORK_KERNELS`] names the
//! fork's call.
//! The DSA glue launches are priced as the fork runs them, eager torch ops
//! (`torch_vllm`).
//!
//! # The proposer
//!
//! Each attention DP rank drafts its own requests at TP1, and the ranks draft
//! concurrently, so the draft costs the slowest rank's call. Every draft layer
//! attends the checkpoint's sliding window. Beside the KDA state vLLM pages
//! the draft as its own group, so the store charges that window per request
//! beside the KDA state, not per context token.

use crate::arch::contract::{
    ArchGroupInput, DsaCpFacts, IterwiseUnifiedModel, SpeculativeArchInput,
    SpeculativeUnifiedModel, UnifiedArchInput,
};
use crate::arch::glm53_flash_vllm_fp8_dp_attn_ep_moe::{
    Glm53FlashDpAttnEpConfigs, Glm53FlashDpAttnEpModel,
};
use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::{atomic, push};
use crate::arch::glm53_vllm_nvfp4_dsa_moe_dflash2::draft_kv_dtype;
use crate::arch::glm53_vllm_nvfp4_dsa_moe_dflash2::{
    draft_kv_bytes_per_token, Dflash2DraftResolved, Dflash2DraftStage,
};
use crate::arch::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision, ModelRole};
use crate::op::Op;
use crate::timing::kernels::{
    KdaRecoverSSMCommitKernel, KdaRecoverSSMCommitKernelConfig, KdaRecoverSSMCommitKernelInput,
};
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, SlotInput,
};

const ARCH_KIND: &str = "glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2";

/// The kernels a GLM-5.3-Flash NVFP4 DFlash2 graph runs where its worklets
/// take a backend choice. Each arch fixes its own set: [`VLLM_FORK_KERNELS`]
/// here, the design's in
/// [`crate::arch::glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2`]. A
/// run config's `backends` map still overrides any role.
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
    kda_conv_verify: crate::worklet::RECOVERSSM_CUTE_BACKENDS,
    kda_commit: crate::worklet::RECOVERSSM_CUTE_BACKENDS,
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

impl Glm53FlashDflash2Kernels {
    /// Set these kernels on the target's worklet configs.
    pub fn apply(&self, configs: &mut Glm53FlashDpAttnEpConfigs) {
        configs.local.router.gemm_backends = self.router_gate.to_vec();
        for kda in [&mut configs.local.kda, &mut configs.kda_tp1] {
            kda.chunk_prefill_backends = self.kda_chunk_prefill.to_vec();
            kda.conv_prefill_backends = self.kda_conv_prefill.to_vec();
            kda.in_out_proj_backends = self.kda_in_out_proj.to_vec();
            kda.conv_verify_backends = self.kda_conv_verify.to_vec();
            kda.commit_backends = self.kda_commit.to_vec();
        }
        for routed in &mut configs.routed {
            routed.fused_moe_backends = self.routed_moe.to_vec();
        }
        configs.local.dsa.topk_backends = self.dsa_topk_decode.to_vec();
        configs.local.dsa.topk_prefill_backends = self.dsa_topk_prefill.to_vec();
        configs.local.dsa.fork_glue_backends = self.dsa_fork_glue.to_vec();
        configs.local.mhc_fused.backends = self.mhc_post_pre.to_vec();
        if let Some(sum) = &mut configs.mhc_post_addend {
            sum.backends = self.mhc_sum_post_pre.to_vec();
        }
        configs.parallel.moe_shared_overlap = self.moe_shared_overlap;
    }
}

/// The draft's KV part of the layout.
const DRAFT_KV_PART: &str = "dflash2_draft";

/// GLM-5.3-Flash NVFP4 DP-attention/EP deployed with a DFlash2 proposer in
/// front of it.
pub struct Glm53FlashDflash2Model {
    target: Glm53FlashDpAttnEpModel,
    /// One RecoverSSM commit call per KDA KV-cache group, run on every
    /// attention DP rank; empty under a per-position verify.
    commit: Vec<Op<KdaRecoverSSMCommitKernel>>,
    /// One proposer per attention DP group, in group order.
    drafts: Vec<Dflash2DraftStage>,
    /// Candidate positions drafted per request per iteration. The compiled tree
    /// assumes this depth.
    draft_tokens: u32,
    /// The target's layout plus the draft's window as one per-request part.
    kv_cache_layout: KvCacheLayout,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
}

impl Glm53FlashDflash2Model {
    fn cost_tree(&self) -> CostTree {
        let mut builder = CostTreeBuilder::new();
        let root = self.compile_root(&mut builder);
        builder.finish(root)
    }

    /// The DFlash2 proposers, one per attention DP group, as one Max node.
    pub(crate) fn compile_drafts(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let mut drafts: Vec<CostNode> = self
            .drafts
            .iter()
            .map(|draft| draft.compile(builder))
            .collect();
        if drafts.len() == 1 {
            drafts.pop().expect("one draft stage")
        } else {
            CostNode::Max {
                overlap: 1.0,
                children: drafts,
            }
        }
    }

    /// Fill [`Self::compile_drafts`]'s slots: each group's proposer over the
    /// rows it scheduled (prefill chunks and verify windows).
    pub(crate) fn eval_drafts(&self, input: &SpeculativeArchInput, ev: &mut Evaluator) {
        for (draft, group) in self.drafts.iter().zip(&input.groups) {
            // Each request's context at the end of its scheduled rows.
            let endpoints: Vec<u32> = group
                .prefill_chunk_pairs
                .iter()
                .map(|&(prefix, append)| prefix + append)
                .chain(group.decode_requests.iter().map(|decode| decode.kv_len))
                .collect();
            draft.eval_group(
                group.request_count(),
                group.batch_tokens,
                &endpoints,
                self.draft_tokens,
                ev,
            );
        }
    }

    pub(crate) fn target(&self) -> &Glm53FlashDpAttnEpModel {
        &self.target
    }

    pub(crate) fn draft_tokens(&self) -> u32 {
        self.draft_tokens
    }

    /// The whole model's root node, minting its slots in `builder`.
    pub(crate) fn compile_root(&self, builder: &mut CostTreeBuilder) -> CostNode {
        let target = self.target.compile_root(builder);
        // Slots are filled in compile order: target, commit, then the drafts,
        // as `eval_into` pushes them.
        let commit_ranks: Vec<CostNode> = if self.commit.is_empty() {
            Vec::new()
        } else {
            self.drafts
                .iter()
                .map(|_| CostNode::Sum(self.commit.iter().map(|op| op.compile(builder)).collect()))
                .collect()
        };
        let draft = self.compile_drafts(builder);
        let width = self.draft_tokens + 1;
        let mut stages = vec![CostNode::Labeled {
            label: format!("target verify [{width} query rows per resident request]"),
            child: Box::new(target),
        }];
        if !commit_ranks.is_empty() {
            stages.push(CostNode::Labeled {
                label: format!(
                    "kda recoverssm commit [{} KDA cache group call(s); Max over attention DP \
                     ranks]",
                    self.commit.len()
                ),
                child: Box::new(CostNode::Max {
                    overlap: 1.0,
                    children: commit_ranks,
                }),
            });
        }
        stages.push(CostNode::Labeled {
            label: "dflash2 proposer [Max over attention DP ranks]".to_string(),
            child: Box::new(draft),
        });
        CostNode::Labeled {
            label: format!(
                "GLM-5.3-Flash NVFP4 + DFlash2 [draft_tokens={}; verify width={width}; {} draft \
                 rank(s)]",
                self.draft_tokens,
                self.drafts.len()
            ),
            child: Box::new(CostNode::Sum(stages)),
        }
    }

    pub(crate) fn eval_into(&self, input: &SpeculativeArchInput, ev: &mut Evaluator) {
        self.check_input(input)
            .unwrap_or_else(|reason| panic!("invalid {ARCH_KIND} input: {reason}"));
        self.target
            .eval_into(&verify_batch(input), &input.dsa_cp, ev);
        for group in &input.groups {
            let requests = group.decode_requests.len() as u32;
            let committed: u32 = group.decode_requests.iter().map(|d| d.committed_rows).sum();
            let commit = KdaRecoverSSMCommitKernelInput {
                batch_size: requests,
                mean_commit_len: if requests == 0 {
                    1.0
                } else {
                    f64::from(committed) / f64::from(requests)
                },
            };
            for op in &self.commit {
                if requests == 0 {
                    ev.push(LeafMetrics::ZERO, || commit.clone().into());
                } else {
                    push(op, commit.clone(), ev);
                }
            }
        }
        self.eval_drafts(input, ev);
    }

    fn eval_checked(
        &self,
        batch: &SpeculativeArchInput,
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
        self.eval_into(batch, &mut evaluator);
        assert_eq!(
            evaluator.filled(),
            self.n_slots,
            "eval must fill every compiled slot"
        );
        drop(evaluator);
        CostTree::aggregate(&self.cost_flat, slots, scratch)
    }
}

/// The verify batch as the target sees it: prefill chunks unchanged, and each
/// decode request as one entry at its final KV length that presents the
/// target's verify width of query rows.
fn verify_batch(input: &SpeculativeArchInput) -> UnifiedArchInput {
    UnifiedArchInput {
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

impl SpeculativeUnifiedModel for Glm53FlashDflash2Model {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        if batch.draft_tokens != self.draft_tokens {
            return Err(format!(
                "draft_tokens {} must equal the compiled {}",
                batch.draft_tokens, self.draft_tokens
            ));
        }
        if batch.groups.len() != self.drafts.len() {
            return Err(format!(
                "{} groups for {} attention DP groups",
                batch.groups.len(),
                self.drafts.len()
            ));
        }
        let width = self.draft_tokens + 1;
        for (index, group) in batch.groups.iter().enumerate() {
            for decode in &group.decode_requests {
                if decode.query_len != width
                    || decode.kv_len < width
                    || !(1..=width).contains(&decode.committed_rows)
                {
                    return Err(format!(
                        "group {index} decode request (kv_len {}, query_len {}, committed_rows {}) \
                         needs query_len {width}, kv_len >= it and 1..={width} committed rows",
                        decode.kv_len, decode.query_len, decode.committed_rows
                    ));
                }
            }
            let decode_tokens = group.decode_requests.len() as u32 * width;
            if group.decode_tokens != decode_tokens
                || group.batch_tokens != group.prefill_tokens + decode_tokens
            {
                return Err(format!("group {index} token counts are inconsistent"));
            }
        }
        self.target
            .check_input_with(&verify_batch(batch), &batch.dsa_cp)
    }

    fn dsa_context_parallel(&self) -> Option<DsaCpFacts> {
        // A peer holds the target's DSA parts; the draft window stays with
        // the owner.
        self.target.dsa_context_parallel()
    }

    fn dsa_rank_time_ms(
        &self,
        prefill_chunk_pairs: &[(u32, u32)],
        segments: &[(u32, u32)],
        decode_kv_lens: &[u32],
    ) -> f64 {
        self.target
            .dsa_rank_time_ms(prefill_chunk_pairs, segments, decode_kv_lens)
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    fn max_model_len(&self) -> u32 {
        self.target.max_model_len
    }

    fn gpus_per_replica(&self) -> u16 {
        self.target.gpus_per_replica()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.target.num_attn_dp_groups()
    }

    /// DFlash drafts `draft_tokens` mask queries per request beside its own
    /// rows; vLLM reserves them in the scheduling budget.
    fn drafting_slots_per_request(&self) -> u32 {
        self.draft_tokens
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

/// Wrap a `target` compiled at verify width `draft_tokens + 1` with one
/// DFlash2 proposer per attention DP group.
pub fn build(
    name: &str,
    target: Glm53FlashDpAttnEpModel,
    draft_tokens: u32,
    draft: &Dflash2DraftResolved,
    bridge: &PerfApiBridge,
) -> Result<Glm53FlashDflash2Model, BuildError> {
    let fit_failed = |reason: String| BuildError::FitFailed {
        kind: ARCH_KIND,
        reason,
    };
    if draft_tokens == 0 || target.verify_width != draft_tokens + 1 {
        return Err(fit_failed(format!(
            "DFlash2 draft_tokens {draft_tokens} needs a target compiled at verify width \
             draft_tokens + 1, got {}",
            target.verify_width
        )));
    }
    let commit = match (&target.kda_commit, target.kda_commitless_verify) {
        (Some(plan), false) => plan
            .cache_group_layers
            .iter()
            .enumerate()
            .map(|(index, &layers)| {
                atomic(
                    name,
                    &format!("kda_recoverssm_commit_group{index}"),
                    KdaRecoverSSMCommitKernelConfig {
                        num_layers: layers.into(),
                        ..plan.commit.clone()
                    },
                    KdaRecoverSSMCommitKernel::build,
                    bridge,
                )
            })
            .collect::<Result<Vec<_>, _>>()?,
        (None, true) => Vec::new(),
        (plan, commitless) => {
            return Err(fit_failed(format!(
                "a verify target compiled {} RecoverSSM commit plan and a {} verify",
                if plan.is_some() { "a" } else { "no" },
                if commitless {
                    "per-position"
                } else {
                    "RecoverSSM"
                }
            )))
        }
    };
    let groups = usize::from(target.num_attn_dp_groups().max(1));
    let drafts = (0..groups)
        .map(|_| Dflash2DraftStage::build(format!("{name}.dflash2"), draft, bridge))
        .collect::<Result<Vec<_>, _>>()?;
    let window = draft_kv_bytes_per_token(draft)?
        .checked_mul(u64::from(draft.sliding_window))
        .ok_or_else(|| fit_failed("DFlash2 draft window KV overflows u64".to_string()))?;
    let kv_cache_layout = target.kv_cache_layout().with_part(
        KvCachePart::per_request(
            DRAFT_KV_PART,
            window,
            KvPrecision::of(draft_kv_dtype(draft)),
        )
        .held_by(ModelRole::Draft),
    );
    let mut model = Glm53FlashDflash2Model {
        target,
        commit,
        drafts,
        draft_tokens,
        kv_cache_layout,
        cost_flat: Vec::new(),
        n_slots: 0,
    };
    let tree = model.cost_tree();
    model.cost_flat = tree.flatten();
    model.n_slots = tree.n_slots();
    Ok(model)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arch::contract::{SpeculativeArchGroupInput, SpeculativeDecodeInput};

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
}
