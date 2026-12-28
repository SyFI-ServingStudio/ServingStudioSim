//! The ways this model can be deployed: one file per `arch` type, with its parameters and how they become a built model.

mod vllm_nvfp4_gdn_dense;

pub use vllm_nvfp4_gdn_dense::VllmNvfp4GdnDense;
