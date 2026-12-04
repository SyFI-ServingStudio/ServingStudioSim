//! GLM-5.3-Flash NVFP4 + DFlash2 as one phase-switched server on one NVLink
//! domain of `N` GPUs: every iteration is either all prefill, run as one
//! tensor-parallel TP-N pass over every attention DP rank's chunks, or all
//! decode, run by the DP-attention / KDA-TP / EP-N DFlash2 decode graph.
//!
//! One CostTree, `Sum[prefill phase, decode phase]`:
//!
//! - prefill phase: the TP-N target ([`Glm53FlashVllmModel`], EP = TP = N,
//!   on the PD prefill head's kernels,
//!   [`crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::SSENGINE_PREFILL_KERNELS`])
//!   over the merged chunk pairs of all groups, then each rank's DFlash2
//!   proposer over its own prefill endpoints (Max over ranks), the proposer
//!   the decode graph runs ([`Glm53FlashDflash2Model::compile_drafts`]);
//! - decode phase: [`Glm53FlashDflash2Model`] unchanged.
//!
//! The inactive phase is walked with a placeholder input and zeroed, so the
//! slot count is fixed and the manifest stays one `iter` section. A batch with
//! both prefill chunks and verify windows is rejected: the worker must run
//! `batch_policy: separate-prefill-global`, which the deployment checks.
//!
//! Weights are counted once: the decode graph's weight set (DP attention
//! replicated, experts EP-N) holds the TP-N prefill shards' bytes too, and the
//! worker's `attn_gpu_memory_gb` is already net of one weight set (the
//! simulator never subtracts weights). What phase switching adds is the TP-N
//! prefill's activation workspace, which the worker deducts from the KV budget
//! ([`SpeculativeUnifiedModel::kv_budget_reserved_bytes`]). The number must be
//! measured (vLLM's startup memory profile of the TP-N prefill at the chunk
//! size); the build fails without it.
//!
//! KV ([`SpeculativeUnifiedModel::phase_switch_kv`], charged by the worker's
//! store): while a prompt prefills, every rank holds a replica (MLA latent,
//! indexer keys and kpool tail whole, one `1/N` head slice of the KDA state);
//! the prompt binds to its decode owner at its final chunk and its KDA state
//! is gathered to the owner's KDA-TP group before it decodes.
//! `kda_state_placement` picks where decode keeps that state: `owner` (all
//! heads on the owner, the DP graph's layout) or `kda_tp_sliced` (each rank
//! of the owner's group its head slice; the owner's layout then charges only
//! its slice).
//!
//! Assumptions:
//! - the DFlash2 draft window stays per rank: the prefill phase's proposer is
//!   each rank's own (Max over ranks) and the replica carries no draft window;
//! - a KDA-TP group is `kda_tp_gpus` consecutive ranks.
//!
//! Prefix reuse: a retained context is balanced over the `N` ranks, each
//! holding `1/N` of the whole decode layout ([`PhaseSwitchKvLayout::retained`]);
//! a hit all-gathers its per-token KV before the first chunk, and the owner
//! scatters a finished context at decode end (`kv/shared/phase_switch_kv.rs`).

use crate::arch::contract::{
    ArchGroupInput, IterwiseUnifiedModel, SpeculativeArchGroupInput, SpeculativeArchInput,
    SpeculativeDecodeInput, SpeculativeUnifiedModel, UnifiedArchInput,
};
use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::Glm53FlashVllmModel;
use crate::arch::glm53_flash_vllm_nvfp4_dflash2::Glm53FlashDflash2Model;
use crate::arch::kv_layout::{KvCacheLayout, KvCachePart};
use crate::arch::PhaseSwitchKvLayout;
use crate::timing::{
    BuildError, CostManifest, CostNode, CostTree, CostTreeBuilder, Evaluator, FlatCostNode,
    LeafMetrics, SlotInput,
};

/// The selector tag.
pub const ARCH_TAG: &str = "glm53_flash_nvfp4_phase_switched_tp_prefill_dflash2";

/// Which phase an iteration runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Prefill,
    Decode,
}

/// The phase of `input`, or why it has none.
pub(crate) fn phase_of(input: &SpeculativeArchInput) -> Result<Phase, String> {
    let prefill = input.groups.iter().any(|group| group.prefill_tokens > 0);
    let decode = input
        .groups
        .iter()
        .any(|group| !group.decode_requests.is_empty());
    match (prefill, decode) {
        (true, false) => Ok(Phase::Prefill),
        (false, true) => Ok(Phase::Decode),
        (true, true) => Err(
            "a phase-switched server runs prefill and decode in separate iterations; this batch \
             mixes prefill chunks and verify windows (use batch_policy: separate-prefill-global)"
                .to_string(),
        ),
        (false, false) => Err("an iteration must carry prefill chunks or verify windows".into()),
    }
}

/// Every group's prefill chunks as one TP group, in group order.
pub(crate) fn merged_prefill(input: &SpeculativeArchInput) -> UnifiedArchInput {
    let mut group = ArchGroupInput {
        batch_tokens: 0,
        prefill_tokens: 0,
        decode_tokens: 0,
        prefill_chunk_pairs: Vec::new(),
        decode_kv_lens: Vec::new(),
        total_kv_len: 0,
    };
    for source in &input.groups {
        group.batch_tokens += source.prefill_tokens;
        group.prefill_tokens += source.prefill_tokens;
        group
            .prefill_chunk_pairs
            .extend_from_slice(&source.prefill_chunk_pairs);
        group.total_kv_len += source.total_kv_len;
    }
    UnifiedArchInput {
        tokens_per_source_rank: vec![group.batch_tokens],
        groups: vec![group],
        back_pass: None,
        dsa_cp: Vec::new(),
    }
}

/// One idle verify window per group: walks the decode phase's slots when
/// prefill runs.
fn decode_placeholder(groups: usize, draft_tokens: u32) -> SpeculativeArchInput {
    let width = draft_tokens + 1;
    SpeculativeArchInput {
        draft_tokens,
        groups: (0..groups)
            .map(|_| SpeculativeArchGroupInput {
                batch_tokens: width,
                prefill_tokens: 0,
                decode_tokens: width,
                prefill_chunk_pairs: Vec::new(),
                decode_requests: vec![SpeculativeDecodeInput {
                    kv_len: width,
                    query_len: width,
                    committed_rows: 1,
                }],
                total_kv_len: 0,
            })
            .collect(),
        tokens_per_source_rank: vec![width; groups],
        dsa_cp: Vec::new(),
    }
}

/// One one-token chunk per group: walks the prefill phase's slots when decode
/// runs.
fn prefill_placeholder(groups: usize, draft_tokens: u32) -> SpeculativeArchInput {
    SpeculativeArchInput {
        draft_tokens,
        groups: (0..groups)
            .map(|_| SpeculativeArchGroupInput {
                batch_tokens: 1,
                prefill_tokens: 1,
                decode_tokens: 0,
                prefill_chunk_pairs: vec![(0, 1)],
                decode_requests: Vec::new(),
                total_kv_len: 0,
            })
            .collect(),
        tokens_per_source_rank: vec![1; groups],
        dsa_cp: Vec::new(),
    }
}

/// Where decode keeps a request's KDA state (selector `kda_state_placement`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KdaStatePlacement {
    /// The owner rank holds all heads (the DP graph's TP1 layout).
    #[default]
    Owner,
    /// Each rank of the owner's KDA-TP group holds its head slice, as the
    /// group's KDA kernels read it.
    KdaTpSliced,
}

pub const KDA_STATE_PLACEMENT_CHOICES: [&str; 2] = ["owner", "kda_tp_sliced"];

/// The KDA part's name in the Flash layouts.
const KDA_PART: &str = "kda";
/// The DFlash2 draft window's part.
const DRAFT_PART: &str = "dflash2_draft";

/// `part` with its bytes (and padding) cut to one of `ways` slices.
fn sliced(part: KvCachePart, ways: u16) -> KvCachePart {
    let ways = u64::from(ways.max(1));
    let mut part = part;
    part.bytes_per_entry = part.bytes_per_entry.div_ceil(ways);
    part.overhead.padded_bytes_per_entry = part
        .overhead
        .padded_bytes_per_entry
        .map(|bytes| bytes.div_ceil(ways));
    part
}

/// `layout` with its KDA part sliced `ways` ways and, when `drop_draft`, no
/// draft window.
fn with_kda_sliced(layout: &KvCacheLayout, ways: u16, drop_draft: bool) -> KvCacheLayout {
    let mut out = KvCacheLayout::new().with_engine(layout.engine);
    for part in &layout.parts {
        if drop_draft && part.name == DRAFT_PART {
            continue;
        }
        out = out.with_part(if part.name == KDA_PART {
            sliced(part.clone(), ways)
        } else {
            part.clone()
        });
    }
    out
}

pub struct Glm53FlashPhaseSwitchedModel {
    prefill: Glm53FlashVllmModel,
    decode: Glm53FlashDflash2Model,
    activation_workspace_bytes: u64,
    kda_state_placement: KdaStatePlacement,
    cost_flat: Vec<FlatCostNode>,
    n_slots: usize,
}

impl Glm53FlashPhaseSwitchedModel {
    fn cost_tree(&self) -> CostTree {
        let mut builder = CostTreeBuilder::new();
        let tp = self.prefill.tp_size;
        let target = self.prefill.compile_root(&mut builder);
        let drafts = self.decode.compile_drafts(&mut builder);
        let prefill = CostNode::Labeled {
            label: format!("prefill phase [TP{tp} target over every rank's chunks]"),
            child: Box::new(CostNode::Sum(vec![
                target,
                CostNode::Labeled {
                    label: "dflash2 proposer over prefill chunks [Max over attention DP ranks]"
                        .to_string(),
                    child: Box::new(drafts),
                },
            ])),
        };
        let decode = CostNode::Labeled {
            label: "decode phase".to_string(),
            child: Box::new(self.decode.compile_root(&mut builder)),
        };
        builder.finish(CostNode::Labeled {
            label: format!(
                "GLM-5.3-Flash NVFP4 phase-switched [TP{tp} prefill | DP decode + DFlash2; one \
                 phase per iteration]"
            ),
            child: Box::new(CostNode::Sum(vec![prefill, decode])),
        })
    }

    fn eval_into(&self, input: &SpeculativeArchInput, ev: &mut Evaluator) {
        let phase = self
            .check_input(input)
            .and_then(|()| phase_of(input))
            .unwrap_or_else(|reason| panic!("invalid {ARCH_TAG} input: {reason}"));
        let groups = input.groups.len();
        let draft_tokens = self.decode.draft_tokens();
        match phase {
            Phase::Prefill => {
                self.prefill.eval_into(&merged_prefill(input), ev);
                self.decode.eval_drafts(input, ev);
                let start = ev.filled();
                self.decode
                    .eval_into(&decode_placeholder(groups, draft_tokens), ev);
                ev.zero_from(start);
            }
            Phase::Decode => {
                let placeholder = prefill_placeholder(groups, draft_tokens);
                self.prefill.eval_into(&merged_prefill(&placeholder), ev);
                self.decode.eval_drafts(&placeholder, ev);
                ev.zero_from(0);
                self.decode.eval_into(input, ev);
            }
        }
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

impl SpeculativeUnifiedModel for Glm53FlashPhaseSwitchedModel {
    fn check_input(&self, batch: &SpeculativeArchInput) -> Result<(), String> {
        match phase_of(batch)? {
            Phase::Decode => self.decode.check_input(batch),
            Phase::Prefill => {
                // The decode graph's own checks cover group count, draft
                // depth and token counts; the merged chunks must suit TP-N.
                self.decode.check_input(batch)?;
                self.prefill.check_input(&merged_prefill(batch))
            }
        }
    }

    /// The decode graph's owner layout; under `kda_tp_sliced` the owner keeps
    /// only its head slice (its peers' slices are cross-partition charges).
    fn kv_cache_layout(&self) -> KvCacheLayout {
        let layout = self.decode.kv_cache_layout();
        match self.kda_state_placement {
            KdaStatePlacement::Owner => layout,
            KdaStatePlacement::KdaTpSliced => {
                with_kda_sliced(&layout, self.decode.target().kda_tp_gpus, false)
            }
        }
    }

    fn phase_switch_kv(&self) -> Option<PhaseSwitchKvLayout> {
        let layout = self.decode.kv_cache_layout();
        let kda = layout
            .parts
            .iter()
            .find(|part| part.name == KDA_PART)
            .cloned()
            .expect("the GLM-5.3-Flash layout has a KDA part");
        let target = self.decode.target();
        Some(PhaseSwitchKvLayout {
            // Every TP-N rank holds the MLA latent, indexer and kpool tail
            // whole and one head slice of the KDA state; the draft window
            // stays with the owner (assumption).
            replica: with_kda_sliced(&layout, self.prefill.tp_size, true),
            retained: layout.clone(),
            kda_state: KvCacheLayout::new()
                .with_engine(layout.engine)
                .with_part(kda),
            kda_state_pieces: u64::from(target.kda_layers) * u64::from(target.kda_state_pages),
            kda_group_gpus: target.kda_tp_gpus,
            kda_sliced: self.kda_state_placement == KdaStatePlacement::KdaTpSliced,
        })
    }

    fn max_model_len(&self) -> u32 {
        self.decode.max_model_len().min(self.prefill.max_model_len)
    }

    fn gpus_per_replica(&self) -> u16 {
        self.decode.gpus_per_replica()
    }

    fn num_attn_dp_groups(&self) -> u16 {
        self.decode.num_attn_dp_groups()
    }

    fn drafting_slots_per_request(&self) -> u32 {
        self.decode.drafting_slots_per_request()
    }

    fn kv_budget_reserved_bytes(&self) -> u64 {
        self.activation_workspace_bytes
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

/// Pair a TP-N prefill target with a DP decode graph on the same `N` GPUs.
pub fn build(
    prefill: Glm53FlashVllmModel,
    decode: Glm53FlashDflash2Model,
    activation_workspace_bytes: u64,
    kda_state_placement: KdaStatePlacement,
) -> Result<Glm53FlashPhaseSwitchedModel, BuildError> {
    let fit_failed = |reason: String| BuildError::FitFailed {
        kind: ARCH_TAG,
        reason,
    };
    let gpus = decode.gpus_per_replica();
    if prefill.tp_size != gpus
        || decode.num_attn_dp_groups() != gpus
        || !prefill.enable_expert_parallel
    {
        return Err(fit_failed(format!(
            "the TP prefill must span the decode graph's GPUs with EP = TP: prefill TP{} (EP {}), \
             decode {gpus} GPUs in {} attention DP groups",
            prefill.tp_size,
            prefill.enable_expert_parallel,
            decode.num_attn_dp_groups()
        )));
    }
    let mut model = Glm53FlashPhaseSwitchedModel {
        prefill,
        decode,
        activation_workspace_bytes,
        kda_state_placement,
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

    fn group(prefill: &[(u32, u32)], decodes: u32, width: u32) -> SpeculativeArchGroupInput {
        let prefill_tokens: u32 = prefill.iter().map(|&(_, append)| append).sum();
        SpeculativeArchGroupInput {
            batch_tokens: prefill_tokens + decodes * width,
            prefill_tokens,
            decode_tokens: decodes * width,
            prefill_chunk_pairs: prefill.to_vec(),
            decode_requests: (0..decodes)
                .map(|_| SpeculativeDecodeInput {
                    kv_len: 100,
                    query_len: width,
                    committed_rows: 1,
                })
                .collect(),
            total_kv_len: 10,
        }
    }

    fn input(groups: Vec<SpeculativeArchGroupInput>) -> SpeculativeArchInput {
        SpeculativeArchInput {
            draft_tokens: 7,
            tokens_per_source_rank: groups.iter().map(|group| group.batch_tokens).collect(),
            dsa_cp: Vec::new(),
            groups,
        }
    }

    #[test]
    fn mixed_prefill_and_decode_input_is_rejected() {
        let mixed = input(vec![group(&[(0, 16)], 0, 8), group(&[], 2, 8)]);
        assert!(phase_of(&mixed)
            .unwrap_err()
            .contains("separate-prefill-global"));
        let empty = input(vec![group(&[], 0, 8), group(&[], 0, 8)]);
        assert!(phase_of(&empty).is_err());
        assert_eq!(
            phase_of(&input(vec![group(&[(0, 16)], 0, 8), group(&[], 0, 8)])),
            Ok(Phase::Prefill)
        );
        assert_eq!(
            phase_of(&input(vec![group(&[], 1, 8), group(&[], 0, 8)])),
            Ok(Phase::Decode)
        );
    }

    #[test]
    fn prefill_chunks_of_every_rank_merge_into_one_tp_group_in_rank_order() {
        let merged = merged_prefill(&input(vec![
            group(&[(0, 16), (32, 8)], 0, 8),
            group(&[], 0, 8),
            group(&[(4, 4)], 0, 8),
        ]));
        let [group] = merged.groups.as_slice() else {
            panic!("one TP group");
        };
        assert_eq!(group.prefill_chunk_pairs, vec![(0, 16), (32, 8), (4, 4)]);
        assert_eq!(group.prefill_tokens, 28);
        assert_eq!(group.batch_tokens, 28);
        assert_eq!(group.decode_tokens, 0);
        assert_eq!(group.total_kv_len, 30);
        assert_eq!(merged.tokens_per_source_rank, vec![28]);
    }

    #[test]
    fn placeholders_are_single_phase() {
        assert_eq!(phase_of(&decode_placeholder(8, 7)), Ok(Phase::Decode));
        assert_eq!(phase_of(&prefill_placeholder(8, 7)), Ok(Phase::Prefill));
    }

    /// Needs the perf_api bridge (`PYTHONPATH` at the repo root), profile.db
    /// rows for both graphs and the routing corpus
    /// (`GLM53_FLASH_TOKEN_CORPUS`); run with `--ignored`.
    #[test]
    #[ignore = "needs the perf_api bridge, profile.db and the routing corpus"]
    fn each_phase_costs_exactly_what_its_components_cost() {
        use crate::arch::config::IterArchSel;
        use crate::timing::PerfApiBridge;
        let bridge = PerfApiBridge::new().unwrap();
        // The launcher resolves the corpus's hf:// path; pass the local copy.
        let corpus = std::env::var("GLM53_FLASH_TOKEN_CORPUS")
            .expect("GLM53_FLASH_TOKEN_CORPUS: local path of the routing corpus manifest");
        let sel: IterArchSel = serde_yaml::from_str(&format!(
            "type: glm53_flash_nvfp4_phase_switched_tp_prefill_dflash2\n\
             model_config: model/config/glm53_flash_nvfp4.json\n\
             fp8: false\n\
             ep_size: 8\n\
             kda_tp_gpus: 8\n\
             prefill_tp_size: 8\n\
             max_model_len: 1048576\n\
             draft_tokens: 7\n\
             prefill_activation_workspace_gb: 0.0\n\
             routing: corpus\n\
             token_corpus_file: {corpus}\n"
        ))
        .unwrap();
        let model = crate::arch::build::glm53_flash_nvfp4_phase_switched_tp_prefill_dflash2(
            &sel,
            "NVIDIA B200",
            "unified",
            &bridge,
        )
        .unwrap();
        let (mut slots, mut scratch) = (Vec::new(), Vec::new());
        let width = 8;
        let mut groups: Vec<_> = (0..8).map(|_| group(&[], 0, width)).collect();
        groups[0] = group(&[], 3, width);
        groups[5] = group(&[], 1, width);
        let decode = input(groups);
        let composite = model.eval_speculative_iter(&decode, &mut slots, &mut scratch);
        let alone = model
            .decode
            .eval_speculative_iter(&decode, &mut slots, &mut scratch);
        assert_eq!(composite.m.time_ms.to_bits(), alone.m.time_ms.to_bits());
        assert_eq!(composite.m.energy_j.to_bits(), alone.m.energy_j.to_bits());

        let mut groups: Vec<_> = (0..8).map(|_| group(&[], 0, width)).collect();
        groups[1] = group(&[(0, 2048), (4096, 1024)], 0, width);
        groups[6] = group(&[(0, 512)], 0, width);
        let prefill = input(groups);
        let composite = model.eval_speculative_iter(&prefill, &mut slots, &mut scratch);
        let target = model
            .prefill
            .eval_iter(&merged_prefill(&prefill), &mut slots, &mut scratch);
        let mut builder = CostTreeBuilder::new();
        let root = model.decode.compile_drafts(&mut builder);
        let tree = builder.finish(root);
        let mut draft_slots = vec![LeafMetrics::ZERO; tree.n_slots()];
        let mut evaluator = Evaluator::new(&mut draft_slots);
        model.decode.eval_drafts(&prefill, &mut evaluator);
        drop(evaluator);
        let drafts = CostTree::aggregate(&tree.flatten(), &draft_slots, &mut scratch);
        assert!(drafts.m.time_ms > 0.0 && target.m.time_ms > 0.0);
        assert_eq!(
            composite.m.time_ms.to_bits(),
            (target.m.time_ms + drafts.m.time_ms).to_bits()
        );
    }
}
