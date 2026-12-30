//! The move of recurrent states between cache blocks → L1 `recurrent_state_copy`.

use kernel::kernels::{RecurrentStateCopyKernelConfig, RecurrentStateCopyKernelInput, RecurrentStateCopySpec};
use language::batch::{IterationBatch, RowCountSource};
use language::dsl;
use crate::SingleKernelOp;

/// Recurrent state bytes of one request.
#[derive(Clone, Copy, Debug)]
pub struct RecurrentStateBytes {
    /// Layers with a convolution window and a recurrent matrix.
    pub layers: u32,
    pub window: u32,
    pub matrix: u32,
    /// Layers with a convolution window only.
    pub window_only_layers: u32,
    pub window_only: u32,
}

/// Copies the states of `copied_requests` to the cache block those requests enter; every request of the iteration is checked. Without
/// `copied_requests` nothing is copied.
pub fn recurrent_state_copy(name: &str, states: RecurrentStateBytes, copied_requests: Option<RowCountSource>) {
    let description = RecurrentStateCopy {
        config: RecurrentStateCopyKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            num_layers: states.layers,
            window_state_bytes: states.window,
            matrix_state_bytes: states.matrix,
            extra_window_layers: states.window_only_layers,
            extra_window_state_bytes: states.window_only,
        },
        copied_requests,
    };
    dsl::record_op(name, Box::new(description), vec![], vec![], vec![]);
}

#[derive(Clone, Debug)]
struct RecurrentStateCopy {
    config: RecurrentStateCopyKernelConfig,
    copied_requests: Option<RowCountSource>,
}

impl SingleKernelOp for RecurrentStateCopy {
    type Spec = RecurrentStateCopySpec;

    fn config(&self) -> &RecurrentStateCopyKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> RecurrentStateCopyKernelInput {
        RecurrentStateCopyKernelInput {
            num_requests: batch.resolve_row_count(RowCountSource::Requests),
            num_copied_requests: self.copied_requests.map_or(0, |requests| batch.resolve_row_count(requests)),
        }
    }
}
