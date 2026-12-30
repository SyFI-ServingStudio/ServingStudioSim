//! The ways this model can be deployed: one file per `arch` type and named after it, with its parameters and how they become a built
//! model.

mod inkling_vllm_nvfp4_rel_attn_moe;

pub use inkling_vllm_nvfp4_rel_attn_moe::InklingVllmNvfp4RelAttnMoe;
