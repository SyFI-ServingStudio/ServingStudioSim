//! Between one row and the residual streams of a hyper-connection model → L1 `residual_stream_map`.

use kernel::kernels::{ResidualStreamMapKernelConfig, ResidualStreamMapKernelInput, ResidualStreamMapSpec, StreamMapOperation};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::SingleKernelOp;

/// Copies each row [rows, hidden] to every stream: [rows, num_streams, hidden].
pub fn broadcast_to_streams(name: &str, hidden: Tensor, num_streams: Dim, max_rows: u32) -> Tensor {
    let info = dsl::tensor_info(hidden);
    let width = info.last_fixed_dimension().clone();
    let output = vec![info.shape[0].clone(), Extent::Fixed(num_streams.clone()), Extent::Fixed(width.clone())];
    record(name, hidden, StreamMapOperation::Broadcast, width, num_streams.get(), output, max_rows)
}

/// The mean of the streams [rows, streams, hidden]: [rows, hidden].
pub fn mean_over_streams(name: &str, residual_stream: Tensor, max_rows: u32) -> Tensor {
    let info = dsl::tensor_info(residual_stream);
    let [rows, num_streams, hidden] = info.shape.as_slice() else { panic!("{name}: {} must be [rows, streams, hidden]", info.name) };
    record(name, residual_stream, StreamMapOperation::Mean, hidden.fixed().clone(), num_streams.fixed().get(), vec![rows.clone(), hidden.clone()], max_rows)
}

fn record(name: &str, input: Tensor, operation: StreamMapOperation, hidden_size: Dim, num_streams: u32, shape: Vec<Extent>, max_rows: u32) -> Tensor {
    let info = dsl::tensor_info(input);
    let description = ResidualStreamMap {
        config: ResidualStreamMapKernelConfig { backends: Vec::new(), gpu_name: dsl::gpu_name(), operation, hidden_size, num_streams, dtype: info.dtype, max_rows },
        row_count_source: info.row_count_source(),
    };
    dsl::record_op(name, Box::new(description), vec![input], vec![NewOutput { name: format!("{name}.output"), shape, dtype: info.dtype }], vec![])[0]
}

#[derive(Clone, Debug)]
struct ResidualStreamMap {
    config: ResidualStreamMapKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for ResidualStreamMap {
    type Spec = ResidualStreamMapSpec;

    fn config(&self) -> &ResidualStreamMapKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> ResidualStreamMapKernelInput {
        ResidualStreamMapKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}
