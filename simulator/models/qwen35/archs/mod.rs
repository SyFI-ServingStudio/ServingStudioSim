//! The ways this model can be deployed: one file per `arch` type, with its parameters and how they become a built model.

mod qwen35_vllm_nvfp4_gdn_dense;

pub use qwen35_vllm_nvfp4_gdn_dense::Qwen35VllmNvfp4GdnDense;
