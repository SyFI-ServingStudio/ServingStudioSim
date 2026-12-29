//! How much of a prompt one step computes.

/// Where a prompt may be cut. The rows a step has belong to the ledger.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    /// Cut prompts only at multiples of this many context tokens, where an
    /// engine can save recurrent state (vLLM's Mamba `align` cache mode).
    pub cut_every: Option<u32>,
}

impl Budget {
    /// Rows to compute of a prompt that continues at `from` with `left`
    /// tokens to go, when the rank has `room` of its `rows_per_rank` left; 0 if it
    /// cannot run.
    pub fn chunk_rows(&self, from: u32, left: u32, room: u32, rows_per_rank: u32) -> u32 {
        let rows = left.min(room);
        let Some(every) = self.cut_every else {
            return rows;
        };
        if rows == 0 {
            return 0;
        }
        // vLLM's `Scheduler._mamba_block_aligned_split`.
        let prompt_end = from + left;
        let mut end = from + rows;
        if end < prompt_end {
            let aligned = end / every * every;
            // A budget smaller than a block may never reach a boundary, so it
            // cuts anywhere and lines up again at the next one.
            if aligned > from || every <= rows_per_rank {
                end = aligned;
            }
        }
        // Stop at the prompt's last boundary, and at the next one if the
        // prompt continues between two.
        let last = prompt_end / every * every;
        let next = if from % every == 0 {
            last
        } else {
            (from / every + 1) * every
        };
        for stop in [last, next] {
            if from < stop && stop < end {
                end = stop;
            }
        }
        end.saturating_sub(from)
    }
}
