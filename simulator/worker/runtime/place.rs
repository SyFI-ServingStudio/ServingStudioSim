//! Which rank a new request runs on.

use common::SessionInput;
use ledger::{Ledger, Rank};

/// How requests without a retained prefix are spread. A request whose prefix
/// some rank retains goes to the rank that retains most of it.
#[derive(Clone, Copy, Debug)]
pub enum Place {
    RoundRobin {
        next: Rank,
    },
    /// vLLM's `DPLBAsyncMPClient.get_core_engine_for_request`: fewest requests
    /// first, waiting ones counted more as memory fills beyond half. Ties go
    /// to the first from a starting rank that moves on each time.
    LeastLoaded {
        next: Rank,
    },
}

impl Place {
    pub fn choose(&mut self, ledger: &Ledger, session: SessionInput) -> Rank {
        let ranks = ledger.ranks().count();
        if let Some(rank) = most_retained(ledger, ranks, session) {
            return rank;
        }
        match self {
            Self::RoundRobin { next } => {
                let rank = *next % ranks;
                *next = rank + 1;
                rank
            }
            Self::LeastLoaded { next } => {
                let first = *next % ranks;
                *next = first + 1;
                let score = |rank: Rank, waiting: usize, active: usize| {
                    let pressure = 6.0 * (ledger.usage(rank) - 0.5).max(0.0);
                    (waiting + active) as f64 + waiting as f64 * pressure
                };
                let scores: Vec<f64> = ledger
                    .ranks()
                    .map(|rank| score(rank.index(), rank.waiting(), rank.active()))
                    .collect();
                (0..ranks)
                    .map(|offset| (first + offset) % ranks)
                    .min_by(|&a, &b| scores[a].total_cmp(&scores[b]))
                    .expect("at least one rank")
            }
        }
    }
}

/// The rank retaining the most of a session's prefix; the lower one on a tie.
fn most_retained(ledger: &Ledger, ranks: usize, session: SessionInput) -> Option<Rank> {
    let id = session.session_id()?;
    let shared = session.declared_prefix_tokens();
    (0..ranks)
        .map(|rank| (ledger.retained(rank, id, shared), rank))
        .filter(|&(tokens, _)| tokens > 0)
        .min_by_key(|&(tokens, rank)| (std::cmp::Reverse(tokens), rank))
        .map(|(_, rank)| rank)
}
