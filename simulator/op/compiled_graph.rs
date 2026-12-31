//! A whole decoder forward that the engine compiled into one device program → `compiled_decoder_graph`. The weights, the KV pool, the
//! collectives, the lm_head and the sampler are inside it, so the signature has only what goes in and out.

use kernel::bridge::DType;
use kernel::kernels::{CompiledDecoderGraphKernelConfig, CompiledDecoderGraphKernelInput, CompiledDecoderGraphSpec};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};

use crate::SingleKernelOp;

/// One execution, on the whole tensor-parallel group, of the program compiled for the bucket that `bucket` counts. Returns the sampled
/// token of every request.
pub fn compiled_decoder_graph(name: &str, config: CompiledDecoderGraphKernelConfig, bucket: RowCountSource, token_ids: Tensor) -> Tensor {
    // The DType has no integer: Fp32 stands for the 4 bytes of a token id.
    let sampled = NewOutput { name: format!("{name}.sampled"), shape: vec![Extent::BatchRows(RowCountSource::Requests)], dtype: DType::Fp32 };
    dsl::record_op(name, Box::new(CompiledGraph { config, bucket }), vec![token_ids], vec![sampled], vec![])[0]
}

#[derive(Clone, Debug)]
struct CompiledGraph {
    config: CompiledDecoderGraphKernelConfig,
    bucket: RowCountSource,
}

impl SingleKernelOp for CompiledGraph {
    type Spec = CompiledDecoderGraphSpec;

    fn config(&self) -> &CompiledDecoderGraphKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> CompiledDecoderGraphKernelInput {
        CompiledDecoderGraphKernelInput { bucket: batch.resolve_row_count(self.bucket) }
    }
}
