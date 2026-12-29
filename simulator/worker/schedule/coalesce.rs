use common::Time;
use ledger::Draft;

use super::{mixed, Rules};

const ENOUGH: usize = 8;
const LONGEST_WAIT: Time = Time::from_ms_u64(2);

/// An idle worker waits up to 2 ms for 8 requests before it starts; a busy one
/// runs [`mixed`]. No engine is known to do this: it is the example of a
/// schedule added without touching the others.
pub fn coalesce(draft: &mut Draft, rules: &Rules) {
    if let Some((waiting, oldest)) = draft.only_fresh() {
        let deadline = oldest + LONGEST_WAIT;
        if waiting < ENOUGH && draft.now() < deadline {
            draft.wake_at(deadline);
            return;
        }
    }
    mixed(draft, rules);
}
