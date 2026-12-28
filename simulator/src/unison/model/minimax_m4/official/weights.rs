//! Target and draft weights of MiniMax's pinned MSA TP8 decode plans.
//!
//! The tensors are [`MinimaxM4ModelCfg::weight_layout`]'s; only their placement
//! follows the plans' own tensor tables (MSA nv_dev, `tp8/*/interface.py`):
//!
//! - The FFN is tensor parallel: every rank holds a 1/8 slice of each of the
//!   384 routed experts, of the shared expert and of the dense FFN.
//! - DCP8 cuts the query heads, W_o and the index query heads over the eight
//!   ranks and keeps the shared K and index K projections whole on each.
//! - TP7-batch cuts the 128 query heads over ranks 1..8, the first ones
//!   taking the remainder (19, 19 and five times 18), with W_k whole on each,
//!   and keeps the index projections on rank 0.
//! - The draft cuts `fc` and the Markov output table with the vocabulary; both
//!   models read an embedding table that every rank keeps whole.
//!
//! One copy per plan: TP7-batch's one-request graphs run on the same weights.

use crate::contract::weight_layout::{WeightComponent, WeightLayout, WeightPlacement, WeightRole};
use crate::unison::model::dspark_draft::DsparkConfig;
use crate::unison::model::minimax_m4::config::MinimaxM4ModelCfg;
use crate::unison::model::minimax_m4::official::config::{OfficialStack, RANKS};
use crate::unison::model::minimax_m4::weights::{dspark_draft_weights, MinimaxM4WeightPlacement};

pub(crate) fn layout(
    target: &MinimaxM4ModelCfg,
    draft: &DsparkConfig,
    stack: OfficialStack,
) -> WeightLayout {
    let mut layout = target
        .weight_layout(&MinimaxM4WeightPlacement::tp_dp(RANKS, 1))
        .with_draft(dspark_draft_weights(draft, RANKS, 1));
    let [target, draft] = layout.models.as_mut_slice() else {
        unreachable!("a target and its draft")
    };
    for layer in &mut target.layers {
        let heads = u64::from(layer.attention.q_heads);
        layer.components = std::mem::take(&mut layer.components)
            .into_iter()
            .flat_map(|c| place_target(c, heads, stack))
            .collect();
    }
    let cut = WeightPlacement::sharded(RANKS);
    for c in &mut target.outside {
        if c.role == WeightRole::Embedding {
            c.placement = WeightPlacement::replicated(RANKS);
        }
    }
    for c in &mut draft.outside {
        if holds(c, "markov_w2") {
            c.placement = cut;
        }
    }
    layout
}

fn holds(c: &WeightComponent, tensor: &str) -> bool {
    c.tensors.iter().any(|t| t.name == tensor)
}

/// The query-head slices of `c` on `ranks` ranks from rank 1 on, as even as
/// whole heads allow: `heads % ranks` ranks hold one head more.
fn cut_by_heads(c: &WeightComponent, heads: u64, ranks: u32) -> Vec<WeightComponent> {
    let (even, more) = (heads / u64::from(ranks), (heads % u64::from(ranks)) as u32);
    [(1, more, even + 1), (1 + more, ranks - more, even)]
        .into_iter()
        .filter(|&(_, count, _)| count > 0)
        .map(|(first, count, each)| {
            let mut part = c.clone();
            for t in &mut part.tensors {
                // W_q's outputs and W_o's inputs are per head.
                let side = if t.name == "o_proj" {
                    &mut t.cols
                } else {
                    &mut t.rows
                };
                *side = *side / heads * each * u64::from(count);
            }
            part.placed(WeightPlacement::sharded(count).starting_at_rank(first))
        })
        .collect()
}

fn place_target(c: WeightComponent, heads: u64, stack: OfficialStack) -> Vec<WeightComponent> {
    let cut = WeightPlacement::sharded(RANKS);
    let whole = WeightPlacement::replicated(RANKS);
    match (c.role, stack) {
        (WeightRole::RoutedExperts, _) => vec![c.placed(cut).sliced(RANKS)],
        (WeightRole::SharedExperts, _) => vec![c.placed(cut)],
        (WeightRole::Attention, OfficialStack::Tp7Batch) => {
            let ranks = RANKS - 1;
            if holds(&c, "kv_proj") {
                vec![c.placed(WeightPlacement::replicated(ranks).starting_at_rank(1))]
            } else {
                cut_by_heads(&c, heads, ranks)
            }
        }
        (WeightRole::Indexer, OfficialStack::Tp7Batch) => {
            vec![c.placed(WeightPlacement::ONE.starting_at_rank(0))]
        }
        (WeightRole::Indexer, OfficialStack::Dcp8) => {
            let (queries, keys): (Vec<_>, Vec<_>) = c
                .tensors
                .into_iter()
                .partition(|t| t.name == "index_q_proj");
            vec![
                WeightComponent::new(WeightRole::Indexer, queries).placed(cut),
                WeightComponent::new(WeightRole::Indexer, keys).placed(whole),
            ]
        }
        _ => vec![c],
    }
}

#[cfg(test)]
mod tests {
    use crate::arch::minimax_m4_ep_moe_dspark::tests::{load_draft, load_target};
    use crate::unison::model::minimax_m4::official::weights::*;

    /// Placement moves bytes between ranks, never parameters.
    #[test]
    fn both_plans_hold_the_same_model() {
        let (target, draft) = (load_target(), load_draft());
        let tp8 = target
            .weight_layout(&MinimaxM4WeightPlacement::tp_dp(RANKS, 1))
            .with_draft(dspark_draft_weights(&draft, RANKS, 1));
        for stack in [OfficialStack::Dcp8, OfficialStack::Tp7Batch] {
            let plan = layout(&target, &draft, stack);
            plan.check_placement().unwrap();
            for (a, b) in plan.models.iter().zip(&tp8.models) {
                let sum = |m: &crate::contract::weight_layout::ModelWeights| {
                    m.components()
                        .fold((0, 0), |(p, n), c| (p + c.params(), n + c.bytes()))
                };
                assert_eq!(sum(a), sum(b), "{stack:?}");
            }
        }
    }

    /// TP7: no query head on rank 0 and no index projection elsewhere; the
    /// seven K copies are whole and ranks 1 and 2 hold 19 of the 128 heads each.
    #[test]
    fn tp7_splits_attention_and_index_by_rank() {
        let plan = layout(&load_target(), &load_draft(), OfficialStack::Tp7Batch);
        let placed = |role| -> Vec<_> {
            plan.models[0].layers[10]
                .components
                .iter()
                .filter(|c| c.role == role)
                .map(|c| {
                    let p = c.placement;
                    (p.shards, p.replicas, p.first_rank)
                })
                .collect()
        };
        assert_eq!(
            placed(WeightRole::Attention),
            [(2, 1, Some(1)), (5, 1, Some(3)), (1, 7, Some(1))]
        );
        let q = &plan.models[0].layers[10].components[0].tensors[0];
        assert_eq!((q.name, q.rows), ("q_proj", 2 * 19 * 256));
        assert_eq!(placed(WeightRole::Indexer), [(1, 1, Some(0))]);
        assert_eq!(placed(WeightRole::SharedExperts), [(8, 1, None)]);
    }
}
