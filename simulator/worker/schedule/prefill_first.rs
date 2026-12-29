use ledger::Draft;

use super::{run_decodes, run_fresh, run_started, Rules};

/// SGLang without mixed chunks: a rank decodes only in a step in which it has
/// no prompt to run. Memory a retraction frees goes to the decodes that caused
/// it; new prompts wait for the next step.
pub fn prefill_first(draft: &mut Draft, rules: &Rules) {
    for rank in draft.ranks() {
        let mut prompts = run_started(draft, rank, rules);
        if !draft.retracted(rank) {
            prompts += run_fresh(draft, rank, rules);
        }
        if prompts == 0 {
            run_decodes(draft, rank, rules);
        }
    }
}
