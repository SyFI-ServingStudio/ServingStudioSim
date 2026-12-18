//! A gated hyper-connection module's up projection fused with the sigmoid gate
//! and the stream mean: vLLM's CuTe-DSL `hc_up_gate_mix_small_m` (`models/
//! qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py`), one launch that
//! replaces the up GEMM and `hc_gate_mix`.
//!
//! Config, Input and payload are those of `hc_down_silu`. The launch serves
//! `M <= HC_UP_GATE_MIX_MAX_M`; the model's larger-M paths are other launches
//! that this kind does not price.

use crate::timing::bridge::{ArgsPayload, KernelKind};
use crate::timing::cache::CacheKind;
use crate::timing::kernels::engine::{register_kernel, KernelSpec};
use crate::timing::kernels::hc_down_silu::{
    enumerate, small_m_grid, HcFusedKernelConfig, HcFusedKernelInput,
};
use crate::timing::sweep::SweepGrid;

/// Largest `M` the model sends to `hc_up_gate_mix_small_m` on SM100.
pub const HC_UP_GATE_MIX_MAX_M: u32 = 32;

pub struct HcUpGateMixSpec;

impl KernelSpec for HcUpGateMixSpec {
    type Config = HcFusedKernelConfig;
    type Input = HcFusedKernelInput;

    const KIND: KernelKind = "hc_up_gate_mix";

    fn sweep_grid(_config: &Self::Config) -> SweepGrid {
        small_m_grid(HC_UP_GATE_MIX_MAX_M)
    }

    fn cache_kind(_backend: &'static str) -> CacheKind {
        CacheKind::Cache1DLinear
    }

    fn enumerate(
        config: &Self::Config,
        grid: &SweepGrid,
        backend: &'static str,
    ) -> Vec<ArgsPayload> {
        enumerate(config, grid, backend)
    }
}

register_kernel!(HcUpGateMixKernel, HcUpGateMixSpec);
