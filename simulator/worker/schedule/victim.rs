//! Who gives way when a decode step lacks memory.

use ledger::{Key, ReqView};

/// The request that started last (vLLM, first come first served).
pub fn newest(r: &ReqView) -> Key {
    (u64::MAX - r.started_seq(), 0, 0)
}

/// The request that emitted least, then the longest input, then the last to
/// enter decode (SGLang).
pub fn fewest_outputs(r: &ReqView) -> Key {
    (
        u64::from(r.emitted()),
        u64::MAX - u64::from(r.input_tokens()),
        u64::MAX - r.decoding_seq(),
    )
}
