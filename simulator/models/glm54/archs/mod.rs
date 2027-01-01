//! The ways this model can be deployed: one file per `arch` type and named after it, with its parameters and how they become a built
//! model. How the model computes is in [`programs`](crate::programs).

mod glm54_vllm_nvfp4_dp_attn_ep_moe;
mod glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2;

pub use glm54_vllm_nvfp4_dp_attn_ep_moe::Glm54VllmNvfp4DpAttnEpMoe;
pub use glm54_vllm_nvfp4_dp_attn_ep_moe_dflash2::Glm54VllmNvfp4DpAttnEpMoeDflash2;
