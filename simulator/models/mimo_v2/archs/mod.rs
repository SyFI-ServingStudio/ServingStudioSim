//! The ways this model can be deployed: one file per `arch` type and named after it, with its parameters and how they become a built
//! model.

mod mimo_v2_vllm_fp8_swa_moe;

pub use mimo_v2_vllm_fp8_swa_moe::MimoV2VllmFp8SwaMoe;
