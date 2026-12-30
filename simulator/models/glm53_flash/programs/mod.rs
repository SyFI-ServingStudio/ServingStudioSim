//! Whole-model programs: the layer order, the communication and the batch rules. An [`arch`](crate::archs) picks one.
//!
//! - [`tensor_parallel`]: one TP group, routed experts split by expert (EP = TP) or by width;
//! - [`pipeline`]: `tensor_parallel`'s layers cut into stages, one GPU each;
//! - [`data_parallel`]: one attention DP rank per GPU, experts split across ranks; [`data_parallel::speculative`] adds a DFlash2 draft.

pub mod data_parallel;
pub mod pipeline;
pub mod tensor_parallel;
