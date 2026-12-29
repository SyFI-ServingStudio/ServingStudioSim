//! Where a prefill chunk may end when the engine checkpoints recurrent state
//! only on block boundaries.

use crate::worker::kv::ResolvedPrefillContext;

/// Where a hybrid engine lets a prefill chunk end when it can checkpoint
/// recurrent state only on block boundaries (vLLM's Mamba `align` cache mode
/// under prefix caching).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ChunkEndAlignment {
    /// Checkpoint interval, in context tokens, that every non-final chunk ends
    /// on: the layout's engine block.
    pub(crate) quantum: u32,
    /// The prompt's last checkpoint sits one block below its last whole block.
    /// vLLM sets this with a drafter that reads target hidden states
    /// (`SpeculativeConfig.use_eagle_block_drop`: EAGLE, MTP, DFlash): its
    /// prefix lookup prunes the last matching block, so the scheduler stops the
    /// prefill one block earlier to cache the state that lookup can reach.
    pub(crate) last_checkpoint_one_block_early: bool,
}

impl ChunkEndAlignment {
    /// Alignment on `quantum` with the last checkpoint on the prompt's last
    /// whole block.
    pub(crate) const fn on_blocks(quantum: u32) -> Self {
        Self {
            quantum,
            last_checkpoint_one_block_early: false,
        }
    }
}

/// The next chunk of `resolved_prefill` that `budget` tokens can carry, ending
/// on a checkpoint boundary when `chunk_end_alignment` is set. `0` means the
/// request cannot run this iteration.
pub(super) fn next_chunk_tokens(
    resolved_prefill: ResolvedPrefillContext,
    budget: u32,
    chunk_end_alignment: Option<ChunkEndAlignment>,
    max_chunk_tokens: u32,
) -> u32 {
    let remaining = resolved_prefill.remaining_prefill_tokens();
    let chunk_tokens = remaining.min(budget);
    match chunk_end_alignment {
        None => chunk_tokens,
        Some(alignment) => {
            let start = resolved_prefill.active_chunk().0;
            checkpoint_aligned_chunk_tokens(
                start,
                start + remaining,
                chunk_tokens,
                alignment,
                max_chunk_tokens,
            )
        }
    }
}

/// vLLM's `Scheduler._mamba_block_aligned_split` for a prompt whose next
/// unprocessed context position is `start` and whose prefill ends at
/// `prefill_end`: clip a `chunk_tokens`-long chunk so the recurrent state it
/// leaves behind sits on a `quantum` boundary and can be checkpointed.
///
/// - A non-final chunk ends on the last boundary it reaches. When `quantum`
///   exceeds the chunk cap no boundary may fit, so the chunk runs sub-block
///   instead and re-aligns at the next boundary.
/// - A chunk starting mid-block stops at the next boundary.
/// - No chunk runs past the prompt's last checkpoint, so its state is cached
///   before the unaligned tail. That checkpoint is the last whole block, or the
///   one before it under `last_checkpoint_one_block_early`.
///
/// The fork's partial-tail hash stop, shared-prefix junction stop, and in-chunk
/// prefill checkpoints are not modeled.
fn checkpoint_aligned_chunk_tokens(
    start: u32,
    prefill_end: u32,
    chunk_tokens: u32,
    alignment: ChunkEndAlignment,
    max_chunk_tokens: u32,
) -> u32 {
    let quantum = alignment.quantum;
    if chunk_tokens == 0 || start >= prefill_end {
        return chunk_tokens;
    }
    let mut end = start + chunk_tokens;
    if end < prefill_end {
        let aligned_end = end / quantum * quantum;
        if aligned_end > start || quantum <= max_chunk_tokens {
            end = aligned_end;
        }
    }
    let next_boundary = (start / quantum + 1) * quantum;
    let last_boundary = (prefill_end / quantum * quantum).saturating_sub(
        if alignment.last_checkpoint_one_block_early {
            quantum
        } else {
            0
        },
    );
    let stops = [
        (start % quantum != 0).then_some(next_boundary),
        Some(last_boundary),
    ];
    let end = stops
        .into_iter()
        .flatten()
        .filter(|&stop| start < stop && stop < end)
        .min()
        .unwrap_or(end);
    end.saturating_sub(start)
}

#[cfg(test)]
mod tests {
    use super::{checkpoint_aligned_chunk_tokens, ChunkEndAlignment};

    const BLOCK: u32 = 2_176;
    /// GLM-5.3-Flash: a 2176-token engine block, no pruning drafter.
    const ALIGNED: ChunkEndAlignment = ChunkEndAlignment::on_blocks(BLOCK);

    #[test]
    fn a_non_final_chunk_ends_on_the_last_checkpoint_boundary_it_reaches() {
        // GLM-5.3-Flash at an 8192-token cap: 3 x 2176, as the trace shows.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 40_000, 8_192, ALIGNED, 8_192),
            6_528
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(6_528, 40_000, 8_192, ALIGNED, 8_192),
            6_528
        );
        // Budget shared with decode still floors to a boundary.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 40_000, 3_837, ALIGNED, 8_192),
            2_176
        );
    }

    #[test]
    fn a_budget_below_one_block_cannot_start_an_aligned_chunk() {
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 40_000, 1_664, ALIGNED, 8_192),
            0
        );
    }

    #[test]
    fn no_chunk_runs_past_the_prompt_last_boundary() {
        // The last 4532 tokens cross 43520 = 20 x 2176; the tail runs separately.
        let prefill_end = 43_700;
        assert_eq!(
            checkpoint_aligned_chunk_tokens(39_168, prefill_end, 4_532, ALIGNED, 8_192),
            4_352
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(43_520, prefill_end, 180, ALIGNED, 8_192),
            180
        );
    }

    #[test]
    fn a_final_chunk_that_crosses_no_boundary_is_not_clipped() {
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 1_801, 1_801, ALIGNED, 8_192),
            1_801
        );
    }

    #[test]
    fn a_block_wider_than_the_cap_runs_sub_block_then_realigns() {
        // GLM-5.3-Flash at a 2048-token cap: 0 -> 2034 -> 2176, as the trace shows.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 5_000, 2_034, ALIGNED, 2_048),
            2_034
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(2_034, 5_000, 2_048, ALIGNED, 2_048),
            142
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(2_176, 5_000, 2_048, ALIGNED, 2_048),
            2_048
        );
    }

    /// Qwen3.8-Flash-Next with MTP: a 3200-token engine block, and the drafter's
    /// prefix lookup prunes the last matching block.
    const MTP_BLOCK: ChunkEndAlignment = ChunkEndAlignment {
        quantum: 3_200,
        last_checkpoint_one_block_early: true,
    };

    #[test]
    fn a_pruning_drafter_moves_the_last_checkpoint_one_block_earlier() {
        // An 8128-token prompt under an 8192 cap runs 3200 + 4928, as the
        // capture shows; without the pruning drafter it would stop at 6400.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 8_128, 8_128, MTP_BLOCK, 8_192),
            3_200
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(3_200, 8_128, 4_928, MTP_BLOCK, 8_192),
            4_928
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(
                0,
                8_128,
                8_128,
                ChunkEndAlignment::on_blocks(3_200),
                8_192
            ),
            6_400
        );
        // A whole-block prompt also stops one block short: 6400 runs 3200 + 3200.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 6_400, 6_400, MTP_BLOCK, 8_192),
            3_200
        );
    }

    #[test]
    fn a_prompt_under_two_blocks_has_no_checkpoint_to_stop_at() {
        // 4096 tokens: the last checkpoint would be 0, so the prompt runs whole.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 4_096, 4_096, MTP_BLOCK, 4_096),
            4_096
        );
    }

    #[test]
    fn non_final_chunks_still_end_on_blocks_with_a_pruning_drafter() {
        // 24576 tokens at an 8192 cap: 9600 -> 16000 -> 19200 (the last
        // checkpoint, 24576 floored to 22400 minus one block) -> 24576.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(3_200, 24_576, 8_176, MTP_BLOCK, 8_192),
            6_400
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(16_000, 24_576, 8_176, MTP_BLOCK, 8_192),
            3_200
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(19_200, 24_576, 5_376, MTP_BLOCK, 8_192),
            5_376
        );
        // A 2048 cap below the block runs sub-block, then realigns: 2048, 1152.
        assert_eq!(
            checkpoint_aligned_chunk_tokens(0, 16_384, 2_048, MTP_BLOCK, 2_048),
            2_048
        );
        assert_eq!(
            checkpoint_aligned_chunk_tokens(2_048, 16_384, 2_048, MTP_BLOCK, 2_048),
            1_152
        );
    }
}
