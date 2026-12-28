//! vLLM's implementation of the strided copies, for every program.

use engine::timing::BackendDefaults;
use engine::unison::dsl::Recording;

use crate::layers::ffn::SCALE_TRANSPOSE_CALL;

/// The call that copies the logits into contiguous rows after the all-gather.
pub(crate) const LOGITS_LAYOUT_COPY_CALL: &str = "logits_layout_copy";

/// Torch's strided copies. The scale transpose is recorded only for FP8 experts whose quantization does not write the transposed layout,
/// the logits copy only in programs that have lm_head and split the vocab.
pub(crate) fn with_strided_copy_backends(defaults: BackendDefaults, recording: &Recording) -> BackendDefaults {
    [SCALE_TRANSPOSE_CALL, LOGITS_LAYOUT_COPY_CALL].into_iter()
        .filter(|copy| recording.calls.iter().any(|call| call.name == *copy))
        .fold(defaults, |defaults, copy| defaults.call(copy, &["torch_strided_copy"]))
}
