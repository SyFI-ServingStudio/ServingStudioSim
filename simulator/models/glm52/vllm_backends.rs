//! The kernels vLLM runs for GLM-5.2, whatever the sharding. Each program adds the kernels of its own collectives and MoE.

use kernel::bridge::DType;
use kernel::kernels::{
    DsaIndexCacheAppendSpec, DsaMqaLogitsPrefillSpec, DsaPagedMqaLogitsDecodeSpec, DsaSparseIndexRemapSpec, DsaSparseMlaAttentionSpec, DsaSparseMlaPrefillSpec,
    DsaTopkPrefillSpec, ElementwiseSpec, MlaCacheAppendSpec, Nvfp4QuantSpec, ResidualRmsNormSpec, RmsNormSpec, SiluAndMulSpec, SingleGemmSpec, VllmMlaRopeSpec,
};
use kernel::BackendDefaults;

/// Backends of vLLM's GLM-5.2 NVFP4 graph that do not depend on the sharding. separate_shared_experts: false when MegaMoE fuses them.
pub fn common_backends(separate_shared_experts: bool) -> BackendDefaults {
    with_torch_linear(common_backends_by_kind(&["flashinfer_trtllm_fp8"]), if separate_shared_experts { &MOE_LINEAR_CALLS } else { &MOE_LINEAR_CALLS[..1] })
}

pub const MOE_LINEAR_CALLS: [&str; 3] = ["moe.router", "moe.shared_experts.gate_up", "moe.shared_experts.down"];

/// Only the entries given by kernel kind. sparse_attention is the sparse attention kernel for decode.
pub fn common_backends_by_kind(sparse_attention: &[&'static str]) -> BackendDefaults {
    BackendDefaults::new()
        .kind::<ResidualRmsNormSpec>(&["vllm_cuda"])
        .kind::<RmsNormSpec>(&["flashinfer"])
        .kind_with_dtype::<SingleGemmSpec>(DType::Bf16, &["torch_linear"])
        .kind::<ElementwiseSpec>(&["triton"])
        .kind::<SiluAndMulSpec>(&["vllm_cuda"])
        .kind::<VllmMlaRopeSpec>(&["vllm_inductor"])
        .call("attention.q_absorb", &["torch_mla_q_absorb"])
        .call("attention.v_up", &["torch_mla_v_up"])
        .kind::<DsaIndexCacheAppendSpec>(&["vllm_cuda"])
        .kind::<DsaTopkPrefillSpec>(&["vllm_cuda"])
        .kind::<DsaMqaLogitsPrefillSpec>(&["deepgemm_fp8"])
        .kind::<DsaPagedMqaLogitsDecodeSpec>(&["deepgemm_fp8"])
        .kind::<DsaSparseMlaPrefillSpec>(&["flashinfer_trtllm_fp8"])
        .kind::<DsaSparseMlaAttentionSpec>(sparse_attention)
        .kind::<MlaCacheAppendSpec>(&["vllm_cuda"])
        .kind::<DsaSparseIndexRemapSpec>(&["vllm_triton"])
        .kind::<Nvfp4QuantSpec>(&["vllm_cuda"])
}

/// The unquantized router and shared experts run F.linear in the Torch / CUDA environment vLLM ships with.
pub fn with_torch_linear(backends: BackendDefaults, calls: &[&str]) -> BackendDefaults {
    calls.iter().fold(backends, |backends, name| backends.call(name, &["torch_linear_vllm"]))
}
