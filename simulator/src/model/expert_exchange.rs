//! How a data-parallel-attention / expert-parallel MoE arch moves routed tokens
//! to the experts and back (`expert_exchange`). Shared by the GLM-5.2/5.3 DP
//! arch (`glm52_vllm_nvfp4_dp_attn_dsa_moe`) and the GLM-5.3-Flash DP arch
//! (`glm53_flash_vllm_fp8_dp_attn_ep_moe`); each arch decides which choices
//! it can build.

/// The `expert_exchange` choice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpertExchange {
    /// vLLM's profiled (quantized) all-gatherv and bf16 reduce-scatterv.
    #[default]
    MeasuredAllgather,
    /// The fixed-pattern MNNVL exchange (`op::comm::fixed_exchange`; NVFP4,
    /// rows at the EP size).
    FixedPattern,
    /// DeepGEMM's `nvfp4_mega_moe`: dispatch, routed and shared experts and
    /// combine in one launch per rank.
    MegaMoe,
}

/// The `expert_exchange` choices the launcher schema advertises.
pub const EXPERT_EXCHANGES: [&str; 3] = ["measured_allgather", "fixed_pattern", "mega_moe"];
