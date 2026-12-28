//! What a program's forward writes: tensors, calls, the batch as symbols, and what an op tells about itself.

pub mod batch;
pub mod config_constants;
pub mod dsl;
pub mod math;
pub mod op_description;
pub mod query_shard;
pub mod single_kernel_op;
pub mod workspace;
