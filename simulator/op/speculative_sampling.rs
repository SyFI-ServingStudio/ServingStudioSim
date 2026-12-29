//! Verification of draft tokens and sampling → L1 `speculative_rejection_sample`.

use kernel::bridge::DType;
use kernel::kernels::{SpeculativeRejectionSampleKernelConfig, SpeculativeRejectionSampleKernelInput, SpeculativeRejectionSampleSpec};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::SingleKernelOp;

/// Accepts a prefix of each request's draft tokens and samples the token after it, from logits [rows, vocab] with logits_per_request
/// rows per request (its drafts and the bonus token). Returns each request's tokens [requests, logits_per_request], int32 as fp32.
pub fn speculative_rejection_sample(name: &str, logits: Tensor, logits_per_request: u32) -> Tensor {
    let info = dsl::tensor_info(logits);
    let description = SpeculativeRejectionSample {
        config: SpeculativeRejectionSampleKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            logits_per_request,
            vocab_size: info.last_fixed_dimension().clone(),
            logits_dtype: info.dtype,
        },
    };
    let shape = vec![Extent::BatchRows(RowCountSource::Requests), Extent::Fixed(Dim::lit(logits_per_request))];
    let output = NewOutput { name: format!("{name}.output"), shape, dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(description), vec![logits], vec![output], vec![])[0]
}

#[derive(Clone, Debug)]
struct SpeculativeRejectionSample {
    config: SpeculativeRejectionSampleKernelConfig,
}

impl SingleKernelOp for SpeculativeRejectionSample {
    type Spec = SpeculativeRejectionSampleSpec;

    fn config(&self) -> &SpeculativeRejectionSampleKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> SpeculativeRejectionSampleKernelInput {
        SpeculativeRejectionSampleKernelInput { num_requests: batch.resolve_row_count(RowCountSource::Requests) }
    }
}
