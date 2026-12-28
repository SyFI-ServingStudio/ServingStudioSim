//! The ways this model can be deployed: one file per `arch` type and named after it, with its parameters and how they become a built
//! model.

mod kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark;

pub use kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark::KimiK31VllmNvfp4TpAttnEpMoeDspark;
