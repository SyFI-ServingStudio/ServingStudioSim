//! How a DSA context-parallel chunk's append splits over the ranks: one
//! contiguous segment per rank, in rank order, each at its own offset into the
//! chunk ([`DsaCpSegment::prefix`] is the context before it).
//!
//! Water-fill: each rank `r` already carries DSA work `base_r` this step (its
//! decodes and DP chunks, and the segments of earlier context-parallel
//! chunks) and would take the chunk at a marginal cost `slope_r` per token,
//! both priced by the model's DSA worklet. The shares level every rank at one
//! finish `L`: `x_r = max(0, (L - base_r) / slope_r)` with `sum x_r = append`,
//! found by bisection; shares are floored and the remainder goes to the rank
//! with the largest share.

use crate::arch::contract::DsaCpSegment;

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

    /// Catches segments that overlap, leave a gap, or give an idle rank an
    /// empty segment.
    #[test]
    fn segments_are_contiguous_and_cover_the_chunk() {
        let segments = contiguous_segments(1000, &[513, 0, 512, 3]);
        assert_eq!(
            segments
                .iter()
                .map(|s| (s.rank, s.prefix, s.tokens))
                .collect::<Vec<_>>(),
            vec![(0, 1000, 513), (2, 1513, 512), (3, 2025, 3)]
        );
    }

    /// Catches a split that ignores the ranks' existing work or their cost
    /// per token, or loses tokens to rounding.
    #[test]
    fn water_fill_levels_the_ranks_and_skips_the_busy_one() {
        // Rank 0 is 10 ms busy at 0.01 ms per token; ranks 1..4 idle. Level
        // L: 3 * L / 0.01 = 600 tokens, L = 2 ms < 10: rank 0 gets none.
        let shares = water_fill_shares(&[10.0, 0.0, 0.0, 0.0], &[0.01; 4], 600);
        assert_eq!(shares, vec![0, 200, 200, 200]);
        // Slopes 1:2 over 300 tokens level at L/1 + L/2 = 300, L = 200.
        let shares = water_fill_shares(&[0.0, 0.0], &[1.0, 2.0], 300);
        assert_eq!(shares, vec![200, 100]);
        // Shares always sum to the append; the remainder goes to the largest.
        let shares = water_fill_shares(&[0.0, 0.0, 0.0], &[1.0, 1.0, 1.0], 100);
        assert_eq!(shares, vec![34, 33, 33]);
    }
}
