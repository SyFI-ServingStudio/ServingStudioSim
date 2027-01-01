//! Whole-model programs: the layer order, the communication and the kernels. An [`arch`](crate::archs) picks one.
//!
//! - [`data_parallel`]: one attention DP rank per GPU, experts split across ranks, optionally with DFlash2.

pub mod data_parallel;
