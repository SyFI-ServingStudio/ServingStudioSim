use ledger::kv_accounting::KvAccounting;
use ledger::{Rank, RankView, Reserve};

/// Set aside a request's whole context, output included, and keep clear what
/// the running ones will grow to. Nothing is ever retracted. It assumes the
/// output length is known.
///
/// What they grow to assumes that every running request decodes in the same
/// steps, so there may be no more of them than one step has rows. vLLM demands
/// the same of its configuration (`max_num_batched_tokens >= max_num_seqs`).
pub struct WholeOutput;

impl Reserve for WholeOutput {
    fn start_units(&self, accounting: &KvAccounting, prompt_end: u32, output_left: u32) -> u64 {
        accounting.footprint(u64::from(prompt_end), u64::from(output_left))
    }

    fn kept_for_running(&self, rank: &RankView) -> u64 {
        rank.peak_units()
    }

    fn may_start(&self, rank: &RankView, _units: u64) -> bool {
        rank.active() < rank.rows_per_rank() as usize
    }

    fn decided(&mut self, _index: Rank, _rank: &RankView) {}
}
