//! Whole-model programs: the layer order, the communication and the batch rules. An [`arch`](crate::archs) picks one.
//!
//! - [`tensor_parallel`]: TP = EP; alone, with the MTP layer as proposer, or as the target of DFlash2;
//! - [`pipeline`]: `tensor_parallel`'s layers cut into stages, one GPU each;
//! - [`data_parallel`]: one attention DP rank per GPU, experts split across ranks, optionally with HiSparse or DFlash2;
//! - [`looped_data_parallel`]: GLM-5.4, `data_parallel`'s deployment with a loop over the middle layers, on vLLM's nightly;
//! - [`all_to_all`]: bf16 / fp8 checkpoint, DP attention, two-sided all-to-all, optionally with the MTP layer;
//! - [`sglang_tensor_parallel`]: SGLang's TP, where each GPU has a slice of the width of every expert, optionally with the MTP layer.

pub mod all_to_all;
pub mod data_parallel;
pub mod looped_data_parallel;
pub mod pipeline;
pub mod sglang_tensor_parallel;
pub mod tensor_parallel;
