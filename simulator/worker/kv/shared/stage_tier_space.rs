//! The host tiers of one pipeline stage's attention-DP ranks as one space.
//!
//! Late binding, not vLLM: any rank may read any session's context, so a
//! context belongs to the stage, not to a rank. The ranks' chains share one
//! clock per tier ([`share`]), and what a rank's last tier evicts moves to a
//! sibling with room before it would leave ([`spill`]). Each chain keeps its
//! own entries, channels and counters.

use std::cell::Cell;
use std::cmp::Reverse;
use std::rc::Rc;

use super::tier_chain::TierChain;

/// Share `chains`' space. Call before anything is stored.
pub(super) fn share(chains: &mut [TierChain]) {
    let tiers = chains.first().map_or(0, TierChain::len);
    let clocks: Vec<Rc<Cell<u64>>> = (0..tiers).map(|_| Rc::new(Cell::new(0))).collect();
    for chain in chains {
        chain.share_space(&clocks);
    }
}

/// Place what `chains[from]`'s last tier evicted on a sibling whose same tier
/// has room, the roomiest. With no room anywhere, the sibling that gets there
/// by dropping the least kept of the entries the policy evicts before it does
/// so; where none gets there the evicted entry leaves, and nothing else
/// changes. Its stay goes on (the clock is shared), so it stands there where
/// it stood here. Returns the siblings whose entries changed (their events to
/// log).
pub(super) fn spill(chains: &mut [TierChain], from: usize) -> Vec<usize> {
    let mut took = Vec::new();
    for (tier, session_id, entry) in chains[from].take_overflow() {
        let key = chains[from].contents(tier).key(session_id, &entry);
        let charge = chains[from].contents(tier).charge_of(&entry);
        let target = (0..chains.len())
            .filter(|&rank| rank != from)
            .filter_map(|rank| {
                let contents = chains[rank].contents(tier);
                if contents.entry(session_id).is_some() {
                    return None;
                }
                let last_out = contents.last_out_for(charge, key)?;
                Some((last_out, Reverse(contents.room()), rank))
            })
            .min();
        let Some((_, _, rank)) = target else {
            continue;
        };
        while charge > chains[rank].contents(tier).room() {
            let first = chains[rank].contents(tier).first_out();
            let first = first.expect("checked to make room");
            chains[rank].evict(tier, first.session_id);
        }
        chains[rank].take_in(tier, session_id, entry);
        if !took.contains(&rank) {
            took.push(rank);
        }
    }
    took
}
