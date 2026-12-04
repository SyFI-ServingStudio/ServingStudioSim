//! GLM-5.3 NVFP4 under vLLM data-parallel attention and expert-parallel MoE
//! ([`Glm52VllmNvfp4DpAttnDsaMoeModel`], TP1 per rank) verifying the GLM-5.3
//! DFlash2 proposer (six GQA layers, hidden 6144, block 8): one TP1 proposer
//! per attention DP rank. Selector tag `glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2`.
//!
//! The target is compiled at verify width `draft_tokens + 1` (see the target's
//! module doc): every decode request presents that many rows at its final KV
//! length. It has no KDA, so nothing is committed after a verify. Each rank
//! drafts its own requests, and the ranks draft concurrently, so the draft
//! costs the slowest rank's call. The draft's KV is full attention per token
//! on the rank that holds the request (vLLM allocates the draft layers as
//! full attention; their window only caps what each draft query reads), so it
//! joins the target's per-token parts. Under HiSparse it is held as its
//! window per request on the GPU (an assumption, see [`build`]).

use crate::arch::contract::{
    DsaCpFacts, IterwiseUnifiedModel, KvHostOffload, SpeculativeArchInput, SpeculativeUnifiedModel,
};
use crate::arch::glm52_vllm_nvfp4_dp_attn_dsa_moe::Glm52VllmNvfp4DpAttnDsaMoeModel;
use crate::arch::glm53_flash_vllm_nvfp4_dflash2::verify_batch;
use crate::arch::glm53_vllm_nvfp4_dsa_moe_dflash2::{
    compile_draft_ranks, draft_kv_bytes_per_token, draft_kv_dtype, eval_draft_ranks, Dflash2DraftResolved,
    Dflash2DraftStage,
};
use crate::arch::kv_layout::{KvCacheLayout, KvCachePart, KvPrecision, ModelRole};
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode,
    LeafMetrics, PerfApiBridge, SlotInput,
};

/// The selector tag.
pub const ARCH_TAG: &str = "glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2";

/// The draft's KV part of the layout.
const DRAFT_KV_PART: &str = "dflash2_draft";

/// GLM-5.3 NVFP4 DP-attention/EP deployed with a DFlash2 proposer per rank.
pub struct Glm53VllmNvfp4DpAttnDflash2Model {
    target: Glm52VllmNvfp4DpAttnDsaMoeModel,
    /// One proposer per attention DP rank, in rank order.
    drafts: Vec<Dflash2DraftStage>,
    /// Candidate positions drafted per request per iteration.
    draft_tokens: u32,
    kv_cache_layout: KvCacheLayout,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
}

impl Glm53VllmNvfp4DpAttnDflash2Model {
    fn cost_tree(&self) -> CostTree {
        let mut builder = CostTreeBuilder::new();
        let target = self.target.compile_root(&mut builder);
        let draft = compile_draft_ranks(&self.drafts, &mut builder);
        let width = self.draft_tokens + 1;
        let root = CostNode::Labeled {
            label: format!(
                "GLM-5.3 NVFP4 DP + DFlash2 [draft_tokens={}; verify width={width}; {} draft \
                 rank(s)]",
                self.draft_tokens,
                self.drafts.len()
            ),
            child: Box::new(CostNode::Sum(vec![
                CostNode::Labeled {
                    label: format!("target verify [{width} query rows per resident request]"),
                    child: Box::new(target),
                },
                CostNode::Labeled {
                    label: "dflash2 proposer [Max over attention DP ranks]".to_string(),
                    child: Box::new(draft),
                },
            ])),
        };
        builder.finish(root)
    }

    fn eval_checked(
        &self,
        batch: &SpeculativeArchInput,
        slots: &mut Vec<LeafMetrics>,
        scratch: &mut Vec<LeafMetrics>,
        inputs: Option<&mut Vec<SlotInput>>,
    ) -> LeafMetrics {
        self.check_input(batch)
            .unwrap_or_else(|reason| panic!("invalid {ARCH_TAG} input: {reason}"));
        slots.clear();
        slots.resize(self.n_slots, LeafMetrics::ZERO);
        let mut evaluator = match inputs {
            Some(inputs) => Evaluator::with_inputs(slots, inputs),
            None => Evaluator::new(slots),
        };
        // Slots are filled in compile order: the target, then the drafts.
        self.target.eval_into(&verify_batch(batch), &mut evaluator);
        eval_draft_ranks(&self.drafts, batch, self.draft_tokens, &mut evaluator);
        assert_eq!(
            evaluator.filled(),
            self.n_slots,
            "eval must fill every compiled slot"
        );
        drop(evaluator);
        CostTree::aggregate(&self.cost_flat, slots, scratch)
    }
}

impl SpeculativeUnifiedModel for Glm53VllmNvfp4DpAttnDflash2Model {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        if batch.draft_tokens != self.draft_tokens {
            return Err(format!(
                "draft_tokens {} must equal the compiled {}",
                batch.draft_tokens, self.draft_tokens
            ));
        }
        if batch.groups.len() != self.drafts.len() {
            return Err(format!(
                "{} groups for {} attention DP ranks",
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
        }
        self.target.check_unified_input(&verify_batch(batch))
    }

    fn kv_cache_layout(&self) -> KvCacheLayout {
        self.kv_cache_layout.clone()
    }

    /// A peer holds the target's cache; the draft's stays with the owner.
    fn dsa_context_parallel(&self) -> Option<DsaCpFacts> {
        self.target.dsa_context_parallel()
    }

    fn dsa_cp_row_ms_per_token(&self) -> f64 {
        self.target.dsa_cp_row_ms_per_token()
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

    fn kv_host_offload(&self) -> Option<KvHostOffload> {
        self.target.kv_host_offload()
    }

    fn max_model_len(&self) -> u32 {
        self.target.max_model_len()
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
/// DFlash2 proposer per attention DP rank.
pub fn build(
    name: &str,
    target: Glm52VllmNvfp4DpAttnDsaMoeModel,
    draft_tokens: u32,
    draft: &Dflash2DraftResolved,
    bridge: &PerfApiBridge,
) -> Result<Glm53VllmNvfp4DpAttnDflash2Model, BuildError> {
    let fit_failed = |reason: String| BuildError::FitFailed {
        kind: ARCH_TAG,
        reason,
    };
    if draft_tokens == 0 || target.verify_width() != draft_tokens + 1 {
        return Err(fit_failed(format!(
            "DFlash2 draft_tokens {draft_tokens} needs a target compiled at verify width \
             draft_tokens + 1, got {}",
            target.verify_width()
        )));
    }
    let drafts = (0..target.num_attn_dp_groups().max(1))
        .map(|_| Dflash2DraftStage::build(format!("{name}.dflash2"), draft, bridge))
        .collect::<Result<Vec<_>, _>>()?;
    let draft_per_token = draft_kv_bytes_per_token(draft)?;
    // Under HiSparse the draft's KV is held as its window per request, like
    // the target's device buffer (which a retained prefix does not keep): an
    // engine that already pages the target's cache per request is assumed to
    // hold only the window the draft attends to (an assumption, the old
    // study's; vLLM's unified pool pages it as full attention, as below).
    let draft_part = if target.kv_host_offload().is_some() {
        let window = draft_per_token
            .checked_mul(u64::from(draft.sliding_window))
            .ok_or_else(|| fit_failed("DFlash2 draft window KV overflows u64".to_string()))?;
        KvCachePart::per_request(DRAFT_KV_PART, window, KvPrecision::of(draft_kv_dtype(draft)))
            .held_by(ModelRole::Draft)
            .not_prefix_reusable()
    } else {
        KvCachePart::per_token(DRAFT_KV_PART, draft_per_token, KvPrecision::of(draft_kv_dtype(draft)))
            .held_by(ModelRole::Draft)
    };
    let kv_cache_layout = target.kv_cache_layout().with_part(draft_part);
    let mut model = Glm53VllmNvfp4DpAttnDflash2Model {
        target,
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
