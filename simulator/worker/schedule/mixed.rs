use ledger::Draft;

use super::{run_decodes, run_fresh, run_started, Rules};

/// vLLM's default: decodes first, then prompts in what budget is left. After
/// a retraction nothing new starts, but started prompts go on.
pub fn mixed(draft: &mut Draft, rules: &Rules) {
    for rank in draft.ranks() {
        run_decodes(draft, rank, rules);
        run_started(draft, rank, rules);
        if !draft.retracted(rank) {
            run_fresh(draft, rank, rules);
        }
    }
}
