//! `op/moe` — MoE dispatch/combine compound ops (L2), unified on the
//! **simulate-as-model** design.
//!
//! One [`sim::simulate_moe_comm`] realizes per-token routing + placement once at
//! op build time and prices ALL six network stages' per-GPU bytes, sampling each
//! stage's realized bottleneck on a token-count grid into a [`BottleneckCurve`]
//! (the L2 analogue of an L1 1D kernel cache: the op's config — routing, top_k,
//! placement, shape — is fixed at init, and the single sweep axis `T` is
//! interpolated at runtime). [`dispatch::MoeDispatchOp`] reads the two dispatch
//! curves; [`combine::MoeCombineOp`] reads the four combine curves. Both price
//! against the `p2p_intra` / `p2p_inter` L1 kernels.

pub mod combine;
pub mod dispatch;
pub mod grouped_fp8_gemm;
pub mod mega_moe_layers;


pub use combine::MoeCombineOp;
pub use dispatch::MoeDispatchOp;
pub use mega_moe_layers::MegaMoeLayersOp;
pub use grouped_fp8_gemm::{
    GroupedFp8GemmWithQuantConfig, GroupedFp8GemmWithQuantInput, GroupedFp8GemmWithQuantOp,
    GroupedGemmConfig, GroupedQuantConfig, QuantRows,
};

 // "MoEComb\0"
