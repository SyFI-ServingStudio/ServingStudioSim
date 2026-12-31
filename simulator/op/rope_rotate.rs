//! RoPE on the end of every head of one tensor, or its inverse, as a launch of its own → L1 `rope_rotate`.

use kernel::kernels::{RopeRotateKernelConfig, RopeRotateKernelInput, RopeRotateSpec};
use kernel::Dim;
use language::batch::{IterationBatch, RowCountSource};
use language::dsl::{self, Extent, NewOutput, Tensor};
use crate::SingleKernelOp;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeDirection {
    Forward,
    Inverse,
}

/// The rotated end of each head, and the most rows the deployment gives a call.
#[derive(Clone, Debug)]
pub struct RopeHeads {
    pub head_dim: Dim,
    pub rope_dim: u32,
    pub max_rows: u32,
}

/// Rotates heads [rows, heads·head_dim] into a new tensor of `output_heads` heads. The heads past the input's stay zero: a query for a
/// kernel that wants more heads than this rank has.
pub fn rope_rotate_into(name: &str, heads: Tensor, shape: &RopeHeads, output_heads: Dim, direction: RopeDirection) -> Tensor {
    let info = dsl::tensor_info(heads);
    let output = NewOutput { name: format!("{name}.output"), shape: vec![info.shape[0].clone(), Extent::Fixed(output_heads.clone() * shape.head_dim.clone())], dtype: info.dtype };
    dsl::record_op(name, Box::new(description(name, heads, shape, output_heads, direction)), vec![heads], vec![output], vec![])[0]
}

/// Rotates heads [rows, heads·head_dim] in place. `stored_heads` is how many heads apart the rows are in memory: more than `heads` has
/// when these are the first heads of a wider tensor.
pub fn rope_rotate_in_place(name: &str, heads: Tensor, shape: &RopeHeads, stored_heads: Dim, direction: RopeDirection) {
    dsl::record_op(name, Box::new(description(name, heads, shape, stored_heads, direction)), vec![heads], vec![], vec![heads]);
}

fn description(name: &str, heads: Tensor, shape: &RopeHeads, output_heads: Dim, direction: RopeDirection) -> RopeRotate {
    let info = dsl::tensor_info(heads);
    let width = info.last_fixed_dimension().clone();
    assert_eq!(width.get() % shape.head_dim.get(), 0, "{name}: {} is not a whole number of {}-wide heads", info.name, shape.head_dim.get());
    let num_heads = width / shape.head_dim.clone();
    RopeRotate {
        config: RopeRotateKernelConfig {
            backends: Vec::new(),
            gpu_name: dsl::gpu_name(),
            output_heads,
            num_heads,
            head_dim: shape.head_dim.clone(),
            rope_dim: shape.rope_dim,
            inverse: direction == RopeDirection::Inverse,
            dtype: info.dtype,
            max_rows: shape.max_rows,
        },
        row_count_source: info.row_count_source(),
    }
}

#[derive(Clone, Debug)]
struct RopeRotate {
    config: RopeRotateKernelConfig,
    row_count_source: RowCountSource,
}

impl SingleKernelOp for RopeRotate {
    type Spec = RopeRotateSpec;

    fn config(&self) -> &RopeRotateKernelConfig {
        &self.config
    }
    fn input(&self, batch: &IterationBatch) -> RopeRotateKernelInput {
        RopeRotateKernelInput { num_tokens: batch.resolve_row_count(self.row_count_source) }
    }
}
