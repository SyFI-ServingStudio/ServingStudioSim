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

use crate::arch::glm53_flash_vllm_fp8_dp_attn_ep_moe::{
    Glm53FlashDpAttnEpConfigs, Glm53FlashDpAttnEpModel,
};
use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::{atomic, push};
use crate::arch::glm53_vllm_nvfp4_dsa_moe_dflash2::draft_kv_dtype;
use crate::arch::glm53_vllm_nvfp4_dsa_moe_dflash2::{
    compile_draft_ranks, draft_kv_bytes_per_token, eval_draft_ranks, Dflash2DraftResolved,
    Dflash2DraftStage,
};
use crate::contract::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision, ModelRole};
use crate::contract::weight_layout::WeightLayout;
use crate::contract::{
    DsaCpFacts, IterwiseUnifiedModel, SpeculativeArchInput, SpeculativeUnifiedModel,
};
use crate::timing::kernels::{
    KdaRecoverSSMCommitKernel, KdaRecoverSSMCommitKernelConfig, KdaRecoverSSMCommitKernelInput,
};
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, SlotInput,
};
use crate::unison::model::glm53_flash_dp_ep::config::{verify_batch, Glm53FlashDflash2Kernels};
use crate::unison::op::compound::Op;

const ARCH_KIND: &str = "glm53_flash_vllm_nvfp4_dp_attn_ep_moe_dflash2";

/// Set `kernels` on the target's worklet configs.
pub(crate) fn apply_kernels(
    kernels: &Glm53FlashDflash2Kernels,
    configs: &mut Glm53FlashDpAttnEpConfigs,
) {
    configs.local.router.gemm_backends = kernels.router_gate.to_vec();
    for kda in [&mut configs.local.kda, &mut configs.kda_tp1] {
        kda.chunk_prefill_backends = kernels.kda_chunk_prefill.to_vec();
        kda.conv_prefill_backends = kernels.kda_conv_prefill.to_vec();
        kda.in_out_proj_backends = kernels.kda_in_out_proj.to_vec();
        kda.conv_verify_backends = kernels.kda_conv_verify.to_vec();
        kda.commit_backends = kernels.kda_commit.to_vec();
    }
    for routed in &mut configs.routed {
        routed.fused_moe_backends = kernels.routed_moe.to_vec();
    }
    configs.local.dsa.topk_backends = kernels.dsa_topk_decode.to_vec();
    configs.local.dsa.topk_prefill_backends = kernels.dsa_topk_prefill.to_vec();
    configs.local.dsa.fork_glue_backends = kernels.dsa_fork_glue.to_vec();
    configs.local.mhc_fused.backends = kernels.mhc_post_pre.to_vec();
    if let Some(sum) = &mut configs.mhc_post_addend {
        sum.backends = kernels.mhc_sum_post_pre.to_vec();
    }
    configs.parallel.moe_shared_overlap = kernels.moe_shared_overlap;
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
    /// The target's weights plus the draft's, one copy per attention DP rank.
    pub weights: Option<WeightLayout>,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
}

impl Glm53FlashDflash2Model {
    pub(crate) fn cost_tree(&self) -> CostTree {
        let mut builder = CostTreeBuilder::new();
        let target = self.target.compile_root(&mut builder);
        // Slots are filled in compile order: target, commit, then the drafts,
        // as `eval_into` pushes them.
        let commit_ranks: Vec<CostNode> = if self.commit.is_empty() {
            Vec::new()
        } else {
            self.drafts
                .iter()
                .map(|_| {
                    CostNode::Sum(
                        self.commit
                            .iter()
                            .map(|op| op.compile(&mut builder))
                            .collect(),
                    )
                })
                .collect()
        };
        let draft = compile_draft_ranks(&self.drafts, &mut builder);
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
        builder.finish(CostNode::Labeled {
            label: format!(
                "GLM-5.3-Flash NVFP4 + DFlash2 [draft_tokens={}; verify width={width}; {} draft \
                 rank(s)]",
                self.draft_tokens,
                self.drafts.len()
            ),
            child: Box::new(CostNode::Sum(stages)),
        })
    }

    fn eval_into(&self, input: &SpeculativeArchInput, ev: &mut Evaluator) {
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
        eval_draft_ranks(&self.drafts, input, self.draft_tokens, ev);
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

impl SpeculativeUnifiedModel for Glm53FlashDflash2Model {
    fn weight_layout(&self) -> Option<WeightLayout> {
        self.weights.clone()
    }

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
        weights: None,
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
}
