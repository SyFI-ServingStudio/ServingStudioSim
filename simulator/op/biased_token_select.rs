//! A step's logits on their way to a greedy token → L1 `biased_token_select`: a vocabulary shard adds its bias and stores them, and after
//! the all-gather the whole row is stored and its largest entry selected.

use kernel::bridge::DType;
use kernel::kernels::{BiasedTokenSelectKernelConfig, BiasedTokenSelectKernelInput, BiasedTokenSelectSpec};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::SingleKernelOp;

/// `logits + bias`, stored as `store_dtype`. Both are [rows, width]. `max_rows`, here and below, is the most rows the deployment gives the call.
pub fn store_biased_logits(name: &str, logits: Tensor, bias: Tensor, store_dtype: DType, max_rows: u32) -> Tensor {
    dsl::expect_shape(name, bias, &logits.shape());
    let stored = stored_logits(name, logits, store_dtype);
    dsl::record_op(name, Box::new(description(logits, true, false, store_dtype, max_rows)), vec![logits, bias], vec![stored], vec![])[0]
}

/// Stores the logits [rows, width] as `store_dtype` and does nothing else.
pub fn store_logits(name: &str, logits: Tensor, store_dtype: DType, max_rows: u32) -> Tensor {
    dsl::record_op(name, Box::new(description(logits, false, false, store_dtype, max_rows)), vec![logits], vec![stored_logits(name, logits, store_dtype)], vec![])[0]
}

/// Stores the logits [rows, width] and selects each row's largest. Returns (stored logits, token ids [rows, 1], int32 held as Fp32 for
/// their 4 bytes).
pub fn select_tokens(name: &str, logits: Tensor, store_dtype: DType, max_rows: u32) -> (Tensor, Tensor) {
    let tokens = NewOutput { name: format!("{name}.token_ids"), shape: vec![logits.shape()[0].clone(), Extent::Fixed(Dim::lit(1))], dtype: DType::Fp32 };
    let outputs = vec![stored_logits(name, logits, store_dtype), tokens];
    let written = dsl::record_op(name, Box::new(description(logits, false, true, store_dtype, max_rows)), vec![logits], outputs, vec![]);
    (written[0], written[1])
}

fn stored_logits(name: &str, logits: Tensor, dtype: DType) -> NewOutput {
    NewOutput { name: format!("{name}.logits"), shape: logits.shape(), dtype }
}

fn description(logits: Tensor, has_bias: bool, returns_argmax: bool, store_dtype: DType, max_rows: u32) -> BiasedTokenSelect {
    let info = dsl::tensor_info(logits);
    BiasedTokenSelect {
        config: BiasedTokenSelectKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            width: info.last_fixed_dimension().clone(),
            has_bias,
            returns_argmax,
            input_dtype: info.dtype,
            store_dtype,
            max_rows,
        },
        row_count_source: info.row_count_source(),
    }
}

#[derive(Clone, Debug)]
struct BiasedTokenSelect {
    config: BiasedTokenSelectKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for BiasedTokenSelect {
    type Spec = BiasedTokenSelectSpec;

    fn config(&self) -> &BiasedTokenSelectKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> BiasedTokenSelectKernelInput {
        BiasedTokenSelectKernelInput { num_rows: batch.resolve_row_count(self.row_count_source) }
    }
}
