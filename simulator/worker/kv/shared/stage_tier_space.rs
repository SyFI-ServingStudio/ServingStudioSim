//! The host tiers of one pipeline stage's attention-DP ranks as one space.
//!
//! Late binding, not vLLM: any rank may read any session's context, so a
//! context belongs to the stage, not to a rank. The ranks' chains share one
//! clock per tier ([`share`]), and what a rank's last tier evicts moves to a
//! sibling with room before it would leave ([`spill`]). Each chain keeps its
//! own entries, channels and counters.

use std::cell::Cell;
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

/// Place what `chains[from]`'s last tier evicted on the sibling whose same
/// tier has the most room. With no room anywhere, the stage's entries the
/// policy evicts before it leave first (the last tier then holds what one
/// shared tier would keep); the evicted entry itself leaves only when it is
/// the first. Its stay goes on (the clock is shared), so it stands there where
/// it stood here. Returns the siblings whose entries changed (their events to
/// log).
pub(super) fn spill(chains: &mut [TierChain], from: usize) -> Vec<usize> {
    let mut took = Vec::new();
    for (tier, session_id, entry) in chains[from].take_overflow() {
        let key = chains[from].contents(tier).key(session_id, &entry);
        let others: Vec<usize> = (0..chains.len())
            .filter(|&rank| rank != from && chains[rank].contents(tier).entry(session_id).is_none())
            .collect();
        // The sibling with the most room, making room there by dropping the
        // stage's first entries to leave while they go before this one.
        let target = loop {
            let roomiest = others
                .iter()
                .map(|&rank| (rank, chains[rank].contents(tier).room()))
                .max_by_key(|&(rank, room)| (room, std::cmp::Reverse(rank)));
            if let Some((rank, room)) = roomiest {
                if chains[rank].contents(tier).charge_of(&entry) <= room {
                    break Some(rank);
                }
            }
            let next_out = others
                .iter()
                .filter_map(|&rank| Some((chains[rank].contents(tier).first_out()?, rank)))
                .min()
                .filter(|&(first, _)| first < key);
            let Some((first, rank)) = next_out else {
                break None;
            };
            chains[rank].evict(tier, first.session_id);
            if !took.contains(&rank) {
                took.push(rank);
            }
            let contents = chains[rank].contents(tier);
            if contents.charge_of(&entry) > contents.capacity() {
                break None;
            }
        };
        let Some(rank) = target else {
            continue;
        };
        chains[rank].take_in(tier, session_id, entry);
        if !took.contains(&rank) {
            took.push(rank);
        }
    }
    took
}
