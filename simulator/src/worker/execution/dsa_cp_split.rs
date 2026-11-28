//! How a DSA context-parallel chunk's append splits over the ranks: one
//! contiguous segment per rank, in rank order, each at its own offset into the
//! chunk ([`DsaCpSegment::prefix`] is the context before it).
//!
//! - **Even:** `append / R` each, the first `append % R` ranks one more.
//! - **Water-fill:** each rank `r` already carries DSA work `base_r` this step
//!   (its decodes and DP chunks, and the segments of earlier context-parallel
//!   chunks) and would take the chunk at a marginal cost `slope_r` per token,
//!   both priced by the model's DSA worklet. The shares level every rank at
//!   one finish `L`: `x_r = max(0, (L - base_r) / slope_r)` with
//!   `sum x_r = append`, found by bisection; shares are floored and the
//!   remainder goes to the rank with the largest share.

use crate::arch::contract::{DsaCpChunk, DsaCpScope, DsaCpSegment};
use crate::worker::admission::DsaCpSplit;
use crate::worker::kv::IterWorkerKv;
use crate::worker::types::IterBatchPlan;

/// One rank's step as the split sees it: its prefill chunks and the context
/// of each decode request.
pub(crate) struct RankDsaWork<'a> {
    pub prefill_chunk_pairs: &'a [(u32, u32)],
    pub decode_kv_lens: Vec<u32>,
    /// Rows the rank schedules (prefill and decode).
    pub rows: u32,
}

/// Lower the plan's context-parallel chunks into `out`: each chunk's index
/// among its owner's prefill admits and its segments over the ranks.
/// `rank_time(own_pairs, segments, decode_kv_lens)` is the model's
/// [`dsa_rank_time_ms`](crate::arch::contract::IterwiseUnifiedModel::dsa_rank_time_ms),
/// read only by the water-fill split. Under [`DsaCpScope::Layer`] a rank's
/// rows also cost `row_ms_per_token` each
/// ([`IterwiseUnifiedModel::dsa_cp_row_ms_per_token`](crate::arch::contract::IterwiseUnifiedModel::dsa_cp_row_ms_per_token)),
/// so the split levels whole ranks: an owner loses its chunk's rows, a
/// segment's rank gains them. Shared by the ordinary and the speculative
/// execution adapters.
pub(crate) fn lower_dsa_cp<K: IterWorkerKv>(
    kv_store: &K,
    batch_plan: &IterBatchPlan,
    split: DsaCpSplit,
    scope: DsaCpScope,
    ranks: &[RankDsaWork<'_>],
    rank_time: impl Fn(&[(u32, u32)], &[(u32, u32)], &[u32]) -> f64,
    row_ms_per_token: f64,
    out: &mut Vec<DsaCpChunk>,
) {
    let row_ms = if scope == DsaCpScope::Layer {
        row_ms_per_token
    } else {
        0.0
    };
    let pair_index = |owner: u16, request| {
        let mut index = 0;
        let mut found = None;
        kv_store.visit_prefill_admits(owner, |admit| {
            if admit == request {
                found = Some(index);
            }
            index += 1;
        });
        found.expect("a context-parallel chunk is one of its owner's prefill admits")
    };
    let chunks: Vec<(u16, u32, u32)> = batch_plan
        .dsa_cp
        .iter()
        .map(|planned| {
            (
                planned.owner,
                pair_index(planned.owner, planned.request),
                planned.broadcast_prefix_tokens,
            )
        })
        .collect();
    // Water-fill: each rank's DSA work without the context-parallel chunks
    // (their owners lose them), grown by each chunk's segments.
    let mut rank_pairs: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut rank_segments: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut bases: Vec<f64> = Vec::new();
    // Each rank's rows outside its context-parallel chunks, times `row_ms`.
    let mut row_bases: Vec<f64> = Vec::new();
    if split == DsaCpSplit::WaterFill {
        for (rank, work) in ranks.iter().enumerate() {
            let pairs = work
                .prefill_chunk_pairs
                .iter()
                .enumerate()
                .filter(|&(index, _)| {
                    !chunks.iter().any(|&(owner, pair, _)| {
                        usize::from(owner) == rank && pair as usize == index
                    })
                })
                .map(|(_, &pair)| pair)
                .collect::<Vec<_>>();
            let moved: u32 = work
                .prefill_chunk_pairs
                .iter()
                .enumerate()
                .filter(|&(index, _)| {
                    chunks.iter().any(|&(owner, pair, _)| {
                        usize::from(owner) == rank && pair as usize == index
                    })
                })
                .map(|(_, &(_, append))| append)
                .sum();
            row_bases.push(row_ms * f64::from(work.rows - moved));
            bases.push(rank_time(&pairs, &[], &work.decode_kv_lens) + row_bases[rank]);
            rank_segments.push(Vec::new());
            rank_pairs.push(pairs);
        }
    }
    for (owner, pair_index, broadcast_prefix_tokens) in chunks {
        let (prefix, append) = ranks[usize::from(owner)].prefill_chunk_pairs[pair_index as usize];
        let shares = match split {
            DsaCpSplit::Even => even_shares(append, ranks.len()),
            DsaCpSplit::WaterFill => {
                let slopes: Vec<f64> = (0..ranks.len())
                    .map(|rank| {
                        let mut with_chunk = rank_segments[rank].clone();
                        with_chunk.push((prefix, append));
                        let grown =
                            rank_time(&rank_pairs[rank], &with_chunk, &ranks[rank].decode_kv_lens);
                        ((grown + row_bases[rank] - bases[rank]) / f64::from(append) + row_ms)
                            .max(f64::MIN_POSITIVE)
                    })
                    .collect();
                water_fill_shares(&bases, &slopes, append)
            }
        };
        let segments = contiguous_segments(prefix, &shares);
        if split == DsaCpSplit::WaterFill {
            for segment in &segments {
                let rank = usize::from(segment.rank);
                rank_segments[rank].push((segment.prefix, segment.tokens));
                row_bases[rank] += row_ms * f64::from(segment.tokens);
                bases[rank] = rank_time(
                    &rank_pairs[rank],
                    &rank_segments[rank],
                    &ranks[rank].decode_kv_lens,
                ) + row_bases[rank];
            }
        }
        out.push(DsaCpChunk {
            owner,
            pair_index,
            segments,
            broadcast_prefix_tokens,
            scope,
        });
    }
}

/// Equal contiguous segments of `append` tokens after `prefix`, over `ranks`.
pub(crate) fn even_shares(append: u32, ranks: usize) -> Vec<u32> {
    let ranks_u32 = ranks as u32;
    let (base, extra) = (append / ranks_u32, append % ranks_u32);
    (0..ranks_u32)
        .map(|rank| base + u32::from(rank < extra))
        .collect()
}

/// Water-filled shares of `append` tokens (module doc). `slopes` must be
/// positive.
pub(crate) fn water_fill_shares(bases: &[f64], slopes: &[f64], append: u32) -> Vec<u32> {
    assert_eq!(bases.len(), slopes.len());
    assert!(
        slopes.iter().all(|&slope| slope > 0.0),
        "slopes must be positive"
    );
    let total = f64::from(append);
    let filled = |level: f64| -> f64 {
        bases
            .iter()
            .zip(slopes)
            .map(|(&base, &slope)| ((level - base) / slope).max(0.0))
            .sum()
    };
    let mut low = bases.iter().copied().fold(f64::INFINITY, f64::min);
    let mut high = bases.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        + total * slopes.iter().copied().fold(0.0, f64::max);
    for _ in 0..200 {
        let mid = 0.5 * (low + high);
        if filled(mid) < total {
            low = mid;
        } else {
            high = mid;
        }
    }
    let exact: Vec<f64> = bases
        .iter()
        .zip(slopes)
        .map(|(&base, &slope)| ((high - base) / slope).max(0.0))
        .collect();
    let mut shares: Vec<u32> = exact
        .iter()
        .map(|&share| (share.floor() as u32).min(append))
        .collect();
    let mut assigned: u32 = shares.iter().sum();
    while assigned > append {
        // Floating error past the total: trim the largest share.
        let largest = argmax(&shares.iter().map(|&s| f64::from(s)).collect::<Vec<_>>());
        shares[largest] -= 1;
        assigned -= 1;
    }
    shares[argmax(&exact)] += append - assigned;
    shares
}

fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (index, &value) in values.iter().enumerate() {
        if value > values[best] {
            best = index;
        }
    }
    best
}

/// `shares` as contiguous segments after `prefix`, in rank order; a rank with
/// no tokens gets none.
pub(crate) fn contiguous_segments(prefix: u32, shares: &[u32]) -> Vec<DsaCpSegment> {
    let mut offset = prefix;
    let mut segments = Vec::new();
    for (rank, &tokens) in shares.iter().enumerate() {
        if tokens > 0 {
            segments.push(DsaCpSegment {
                rank: rank as u16,
                prefix: offset,
                tokens,
            });
            offset += tokens;
        }
    }
    segments
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn even_split_is_contiguous_and_covers_the_chunk() {
        assert_eq!(
            even_shares(4099, 8),
            vec![513, 513, 513, 512, 512, 512, 512, 512]
        );
        let segments = contiguous_segments(1000, &even_shares(4099, 8));
        assert_eq!(segments.len(), 8);
        assert_eq!(segments[0].prefix, 1000);
        assert_eq!(segments[1].prefix, 1513);
        let last = segments.last().unwrap();
        assert_eq!(last.prefix + last.tokens, 1000 + 4099);
        // Fewer tokens than ranks: the idle ranks get no segment.
        let short = contiguous_segments(0, &even_shares(3, 8));
        assert_eq!(
            short
                .iter()
                .map(|s| (s.rank, s.prefix, s.tokens))
                .collect::<Vec<_>>(),
            vec![(0, 0, 1), (1, 1, 1), (2, 2, 1)]
        );
    }

    #[test]
    fn water_fill_levels_the_ranks_and_skips_the_busy_one() {
        // Equal slopes: the idle ranks fill up to the busy rank's level
        // first. Rank 0 is 10 ms busy at 0.01 ms per token; ranks 1..4 idle.
        // Level L: 3 * L / 0.01 = 600 tokens, L = 2 ms < 10: rank 0 gets none.
        let shares = water_fill_shares(&[10.0, 0.0, 0.0, 0.0], &[0.01; 4], 600);
        assert_eq!(shares, vec![0, 200, 200, 200]);
        // A cheaper rank takes proportionally more: slopes 1:2 over 300 tokens
        // level at L with L/1 + L/2 = 300, L = 200: 200 and 100 tokens.
        let shares = water_fill_shares(&[0.0, 0.0], &[1.0, 2.0], 300);
        assert_eq!(shares, vec![200, 100]);
        // Shares always sum to the append; the remainder goes to the largest.
        let shares = water_fill_shares(&[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0], 100);
        assert_eq!(shares.iter().sum::<u32>(), 100);
        assert_eq!(shares, vec![34, 33, 33]);
    }
}
