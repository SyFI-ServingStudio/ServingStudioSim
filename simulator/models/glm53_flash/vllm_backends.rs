//! vLLM's eager torch launches, for every program.

use kernel::BackendDefaults;
use language::dsl::Recording;

use crate::layers::dsa::{OUTPUT_FILL_CALL, QUERY_CONCAT_CALL};
use crate::layers::ffn::SCALE_TRANSPOSE_CALL;

/// The call that copies the logits into contiguous rows after the all-gather.
pub(crate) const LOGITS_LAYOUT_COPY_CALL: &str = "logits_layout_copy";

/// The launches that are one eager torch kernel each, with the backend that times it. Which ones a program has depends on the kernel path:
/// the scale transpose needs FP8 experts whose quantization does not write the transposed layout, the logits copy an lm_head and a split
/// vocab, the MLA copies [`crate::config::Glm53FlashKernelPath::mla_layout_copies`].
const EAGER_TORCH_CALLS: [(&str, &str); 4] = [
    (SCALE_TRANSPOSE_CALL, "torch_strided_copy"),
    (LOGITS_LAYOUT_COPY_CALL, "torch_strided_copy"),
    (QUERY_CONCAT_CALL, "torch_cat_transposed_vllm"),
    (OUTPUT_FILL_CALL, "torch_masked_fill_vllm"),
];

pub(crate) fn with_eager_torch_backends(defaults: BackendDefaults, recording: &Recording) -> BackendDefaults {
    EAGER_TORCH_CALLS.into_iter()
        .filter(|(name, _)| recording.calls.iter().any(|call| call.name == *name))
        .fold(defaults, |defaults, (name, backend)| defaults.call(name, &[backend]))
}
