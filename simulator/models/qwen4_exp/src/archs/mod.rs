//! The ways this model can be deployed: one file per `arch` type and named after it, with its parameters and how they become a built
//! model.

mod qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative;

pub use qwen4_exp_vllm_nvfp4_gdn_qsa_moe_speculative::Qwen4ExpVllmNvfp4GdnQsaMoeSpeculative;
