//! `arch` (L4) — per-worker-type model_arch wire files + the L4↔L5 data
//! contract. Each model_arch picks an L3 worklet set, forwards `ModelCfg` + its
//! own numeric parallel struct (`DenseParallel` / `DenseTpParallel` /
//! `DpAttnTpFfnParallel` / …) 1:1 into worklet configs, and assembles a
//! build/cost model. See doc/detailed_design/L4.md.

pub mod build;
pub mod deepseek_v41_deepinfer_dflash;
pub mod deepseek_v41_dspark_plumbing;
pub mod deepseek_v41_vllm;
pub mod deepseek_v41_vllm_dspark;
pub mod deepseek_v41_vllm_dp_attn_ep_moe;
pub mod deepseek_v41_vllm_dp_attn_ep_moe_dspark;
pub mod deepseek_v41_vllm_pp;
pub mod deepseek_v4_vllm;
pub mod ergo_vllm_mxfp4_pp;
pub mod ergo_vllm_mxfp4_tp_attn_ep_moe_dspark;
pub mod glm52_sglang_nvfp4_tp_dsa_moe;
pub mod glm52_vllm_dsa_moe;
pub mod glm52_vllm_nvfp4_dp_attn_dsa_moe;
pub mod glm52_vllm_nvfp4_dsa_moe;
pub mod glm52_vllm_nvfp4_pp_dsa_moe;
pub mod glm53_flash_nvfp4_dp_attn_kda_tp_fused_ep_moe_dflash2;
pub mod glm53_flash_vllm_fp8_dp_attn_ep_moe;
pub mod glm53_flash_vllm_fp8_kda_dsa_moe;
pub mod glm53_flash_vllm_fp8_pp_kda_dsa_moe;
pub mod glm53_flash_vllm_nvfp4_dflash2;
pub mod glm53_flash_weights;
pub mod kimi_k31_vllm_nvfp4_tp_attn_ep_moe_dspark;
pub mod inkling_vllm_nvfp4_rel_attn_moe;
pub mod glm53_vllm_nvfp4_dsa_moe_dflash2;
pub mod glm53_vllm_nvfp4_dp_attn_ep_moe_dflash2;
pub mod llama3_dense;
pub mod llama3_dense_tp;
pub mod llama3_dp_attn_tp_ffn;
pub mod minimax_m4_ep_moe_dspark;
pub mod minimax_m4_official;
pub mod mimo_v2_vllm_fp8_swa_moe;
pub mod qwen35_vllm_nvfp4_gdn_dense;
pub mod qwen36_local;
pub mod qwen4_exp_vllm_nvfp4_gdn_qsa_moe;
pub mod qwen3_attn_layerwise;
pub mod qwen3_ffn_moe_layerwise;
pub mod qwen3_fp8_ffn_moe_layerwise;
pub mod qwen3_moe_dp_attn_ep_ffn;
pub mod qwen3_moe_fp8_dp_attn_ep_ffn;
pub mod qwen3_vllm_moe_dp_attn_ep_ffn;
mod weight_crosscheck;

pub use crate::arch::deepseek_v41_vllm::{
    DeepseekV41VllmConfigs, DeepseekV41VllmModel, DeepseekV41VllmResolved,
};
pub use deepseek_v41_vllm_dp_attn_ep_moe_dspark::{
    DeepseekV41DpDsparkConfigs, DeepseekV41VllmDpDsparkModel,
};
pub use crate::arch::deepseek_v41_vllm_dspark::{
    DeepseekV41DsparkConfigs, DeepseekV41VllmDsparkModel,
};
pub use crate::arch::deepseek_v4_vllm::{
    DeepseekV4VllmConfigs, DeepseekV4VllmModel, DeepseekV4VllmResolved,
};
pub use crate::arch::glm52_sglang_nvfp4_tp_dsa_moe::{
    Glm52SglangNvfp4TpDsaMoeConfigs, Glm52SglangNvfp4TpDsaMoeModel,
    Glm52SglangNvfp4TpDsaMoeResolved,
};
pub use crate::arch::glm52_vllm_dsa_moe::{
    Glm52VllmDsaMoeConfigs, Glm52VllmDsaMoeModel, Glm52VllmDsaMoeResolved,
};
pub use crate::arch::glm52_vllm_nvfp4_dp_attn_dsa_moe::{
    Glm52VllmNvfp4DpAttnConfigs, Glm52VllmNvfp4DpAttnDsaMoeModel, Glm52VllmNvfp4DpAttnResolved,
};
pub use crate::arch::glm52_vllm_nvfp4_dsa_moe::{
    Glm52VllmNvfp4DsaMoeConfigs, Glm52VllmNvfp4DsaMoeModel, Glm52VllmNvfp4DsaMoeResolved,
    Glm52VllmNvfp4DsaMoeSpeculativeModel,
};
pub use crate::arch::glm52_vllm_nvfp4_pp_dsa_moe::{
    Glm52VllmNvfp4PpConfigs, Glm52VllmNvfp4PpDsaMoeModel, Glm52VllmNvfp4PpResolved,
    Glm52VllmNvfp4PpStageModel,
};
pub use crate::arch::glm53_flash_vllm_fp8_kda_dsa_moe::Glm53FlashVllmModel;
pub use crate::arch::glm53_flash_vllm_fp8_pp_kda_dsa_moe::{
    Glm53FlashVllmFp8PpModel, Glm53FlashVllmFp8PpStageModel,
};
pub use glm53_vllm_nvfp4_dsa_moe_dflash2::{
    Dflash2DraftResolved, Glm53VllmNvfp4DsaMoeDflash2Model,
};
pub use crate::arch::inkling_vllm_nvfp4_rel_attn_moe::{
    InklingVllmConfigs, InklingVllmModel, InklingVllmResolved,
};
pub use crate::arch::llama3_dense::Llama3DenseModel;
pub use crate::arch::llama3_dense_tp::Llama3DenseTpModel;
pub use crate::arch::llama3_dp_attn_tp_ffn::Llama3DpAttnTpFfnModel;
pub use crate::arch::mimo_v2_vllm_fp8_swa_moe::{
    MimoV2VllmConfigs, MimoV2VllmModel, MimoV2VllmResolved,
};
pub use crate::arch::qwen35_vllm_nvfp4_gdn_dense::{
    Qwen35VllmConfigs, Qwen35VllmModel, Qwen35VllmResolved,
};
pub use crate::arch::qwen36_local::{Qwen36LocalConfigs, Qwen36LocalModel, Qwen36LocalResolved};
pub use crate::arch::qwen4_exp_vllm_nvfp4_gdn_qsa_moe::{
    Qwen4ExpVllmConfigs, Qwen4ExpVllmResolved, Qwen4ExpVllmSpeculativeModel,
};
pub use crate::arch::qwen3_attn_layerwise::Qwen3AttnLayerwiseModel;
pub use crate::arch::qwen3_ffn_moe_layerwise::Qwen3FfnMoeLayerwiseModel;
pub use crate::arch::qwen3_fp8_ffn_moe_layerwise::Qwen3Fp8FfnMoeLayerwiseModel;
pub use crate::arch::qwen3_moe_dp_attn_ep_ffn::Qwen3MoeDpAttnEpFfnModel;
pub use crate::arch::qwen3_moe_fp8_dp_attn_ep_ffn::Qwen3MoeFp8DpAttnEpFfnModel;
pub use crate::arch::qwen3_vllm_moe_dp_attn_ep_ffn::Qwen3VllmMoeDpAttnEpFfnModel;
